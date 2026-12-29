"""Make a synthetic market and the model inputs the predictor's own code builds from it, for `check_features`.

    uv run --project ../chud-money-predictor python tools/golden_features.py weights/golden_mid
    uv run --project ../chud-money-predictor python tools/golden_features.py --tail weights/golden_tail
    ./target/release/check_features weights/golden_mid weights/golden_tail

The market is random but shaped like the real feeds: book changes in bursts inside one exchange millisecond,
trades, a BRTI index, Coinbase spot and futures quotes from a ticker and a book, late and out-of-order
messages, and outages. `--tail` trades above 90 cents, where the tick is a tenth of a cent.

The expected inputs come from the training path itself: `chud_replay.touch_events`, `dataset.columns`,
`dataset.extra_columns`, `coinbase.Quotes.load`, `Store.inputs` and `orders.order_features`.

Writes `<out>.json`, every message in the order the engine would receive it, and `<out>.bin`, float32: per
sampled row its events (channels, context), globals and order features.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch

from chud_predictor.coinbase import DEPTH as DEPTH_COLS
from chud_predictor.coinbase import Quotes
from chud_predictor.dataset import COLUMNS, EXTRAS, columns, extra_columns
from chud_predictor.model import ModelConfig
from chud_predictor.orders import order_features
from chud_predictor.store import Store
from chud_predictor.windows import US, Window

EXTRA_INPUTS = ("seen", "flow", "spot", "perp")
HOUR = datetime(2026, 12, 1, 12)
OPEN = int((HOUR - datetime(1970, 1, 1)).total_seconds()) * US
STRIKE = 95_000.0
#: per sampled row: side, share of the queue ahead (negative: a new order), ticks behind the best price
ORDERS = [(0, -1.0, 0), (1, 0.0, 0), (0, 0.3, 1), (1, 1.0, 2), (0, -1.0, 3), (1, 0.7, 0)]
DELAY_MS = 37.5


def book_rows(rng: np.random.Generator, tail: bool, n: int) -> dict[str, np.ndarray]:
    step = 1 if tail else 10
    centre = [940, 50] if tail else [470, 510]                    # best yes bid and best no bid
    size: list[dict[int, int]] = [{}, {}]
    rows = []                                                     # ts, side, price, size, snap
    t = OPEN + 500_000
    for side in (0, 1):
        for k in range(14):
            size[side][centre[side] - k * step] = int(rng.integers(100, 30_000))
            rows.append((t, side, centre[side] - k * step, size[side][centre[side] - k * step], True))
    t += 3000
    while len(rows) < n:
        if rng.random() > 0.3:
            t += 1000 * int(rng.geometric(1 / 15))
        side = int(rng.integers(2))
        best = max(size[side], default=centre[side])
        other = max(size[1 - side], default=centre[1 - side])
        u = rng.random()
        if u < 0.08:
            price = best + step
        elif u < 0.10 and tail:
            price = best - int(rng.integers(100, 300))            # far behind: the store's coarse price code
        else:
            price = best - step * (int(rng.geometric(0.35)) - 1)
        if price < 1 or price + other >= 1000:
            continue
        have = size[side].get(price, 0)
        if have and rng.random() < 0.45 and len(size[side]) > 2:
            delta = -have if rng.random() < 0.3 else -int(rng.integers(1, have + 1))
        else:
            delta = int(rng.integers(100, 30_000))
        size[side][price] = have + delta
        if size[side][price] == 0:
            del size[side][price]
        rows.append((t, side, price, delta, False))
    ts, side, price, sz, snap = (np.array(c) for c in zip(*rows))
    recv = np.maximum.accumulate(ts + rng.integers(1000, 8000, ts.size))
    recv[snap] = recv[snap][-1]
    recv = np.maximum.accumulate(recv)
    seq = np.where(snap, 1, np.cumsum(~snap) + 1)
    return {"ts": ts.astype(np.int64), "side": side.astype(np.uint8), "price": price.astype(np.int32), "size": sz.astype(np.int64), "snap": snap,
            "seq": seq.astype(np.int64), "recv": recv.astype(np.int64)}


def index_rows(rng: np.random.Generator, until: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = OPEN - 330 * US + np.cumsum(rng.integers(900_000, 1_100_000, 2000))
    ts = ts[ts < until]
    value = STRIKE * np.exp(np.cumsum(rng.normal(0, 0.3e-4, ts.size)) + 2e-4)
    recv = ts + rng.integers(50_000, 300_000, ts.size)
    late = rng.random(ts.size) < 0.03
    late[:40] = False
    recv[late] += 1_500_000                                       # arrives after its successor: older news
    return ts, value, recv


def quote_rows(rng: np.random.Generator, index: tuple[np.ndarray, np.ndarray, np.ndarray], until: int, premium: float, outage: tuple[int, int]) -> pl.DataFrame:
    """A product's ticker and book messages as `coinbase.build_day` merges them."""
    ts = OPEN - 100 * US + np.cumsum(rng.integers(5_000, 80_000, 20_000))
    ts = ts[(ts < until) & ~((ts >= OPEN + outage[0] * US) & (ts < OPEN + outage[1] * US))]
    n = ts.size
    mid = np.interp(ts, index[0], index[1]) * (1 + premium) + rng.normal(0, 2, n)
    half = rng.integers(1, 400, n) / 100
    book = rng.random(n) < 0.5
    depth = np.where(book[:, None], rng.gamma(2, 3, (n, 4)), np.nan)
    depth[rng.random(n) < 0.02] *= 0                              # a band with nothing in it
    recv = ts + rng.integers(5_000, 150_000, n)
    df = pl.DataFrame({"recv": recv, "ts": ts, "bid": np.round(mid - half, 2), "ask": np.round(mid + half, 2), "bid_size": rng.gamma(2, 1, n), "ask_size": rng.gamma(2, 1, n),
                       **{c: depth[:, i] for i, c in enumerate(DEPTH_COLS)}}).with_columns(pl.col(*DEPTH_COLS).fill_nan(None))
    return df.sort("recv", "ts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tail", action="store_true", help="a market trading above 90 cents")
    ap.add_argument("--rows", type=int, default=20_000, help="book messages")
    ap.add_argument("--samples", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed + a.tail)

    book = book_rows(rng, a.tail, a.rows)
    until = int(book["ts"][-1]) + 5 * US
    trade_ts = np.sort(rng.integers(OPEN, until, 2500))
    trades = {"ts": trade_ts, "price": np.full(2500, 500, np.int32), "size": rng.integers(100, 5000, 2500), "taker_yes": rng.random(2500) < 0.5}
    index = index_rows(rng, until)
    quotes = {"spot": quote_rows(rng, index, until, 0.0, (60, 66)), "perp": quote_rows(rng, index, until, 3e-4, (120, 190))}

    # The predictor's path. load_hour hands a window its index sorted by index time, from 300 s before the open.
    lo = np.searchsorted(index[0], OPEN - 300 * US)
    w = Window("GOLDEN", OPEN, OPEN + 900 * US, STRIKE, True, book, trades, index[0][lo:], index[1][lo:], index[2][lo:])
    e = w.events(10)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, df in quotes.items():
            p = root / "coinbase" / name / f"date={HOUR:%Y-%m-%d}" / f"{HOUR:%H}.parquet"
            p.parent.mkdir(parents=True)
            df.with_columns(pl.col(*DEPTH_COLS).forward_fill()).filter(pl.col("ts") >= pl.col("ts").cum_max()).write_parquet(p)
        spot, perp = (Quotes.load(root / "coinbase", name, HOUR) for name in ("spot", "perp"))
        cols = columns(w, e) | extra_columns(w, e["ts"], (e["flow_buy"], e["flow_sell"]), spot, perp)
        day = root / "events" / f"date={date(2026, 12, 1)}"
        day.mkdir(parents=True)
        for name, (dtype, _) in (COLUMNS | EXTRAS).items():
            np.save(day / f"{name}.npy", cols[name].astype(dtype))
        n = int(e["ts"].size)
        (day / "meta.json").write_text(json.dumps({"day": "2026-12-01", "events": n, "windows": [{"ticker": "GOLDEN", "open_us": OPEN, "n": n, "strike": STRIKE, "yes_won": True}]}))
        store = Store(root / "events", [date(2026, 12, 1)], device="cpu", extras=EXTRA_INPUTS)
    cfg = ModelConfig.with_inputs(EXTRA_INPUTS)
    rows = np.unique(np.concatenate([[cfg.context - 1, n - 2], rng.integers(cfg.context - 1, n - 1, a.samples)]))
    i = torch.from_numpy(rows)
    events, glob = store.inputs(i, cfg)
    side, share, offset = (torch.tensor([o[k] for o in ORDERS]).expand(len(rows), -1) for k in range(3))
    feats = order_features(store, i, side, share.float(), offset, torch.full((len(rows),), DELAY_MS))

    # Every message in arrival order. At equal times: trades (taken to arrive with no delay), index, quotes, book.
    msgs: list[tuple[int, int, list]] = []
    msgs += [(int(t), 0, ["trade", int(t), int(s), bool(y)]) for t, s, y in zip(trades["ts"], trades["size"], trades["taker_yes"])]
    msgs += [(int(r), 1, ["index", int(r), int(t), float(v)]) for t, v, r in zip(*index)]
    for k, name in enumerate(("spot", "perp")):
        for r in quotes[name].iter_rows(named=True):
            depth = None if r["bid1"] is None else [r[c] for c in DEPTH_COLS]
            msgs.append((r["recv"], 2 + k, [name, r["recv"], r["ts"], r["bid"], r["ask"], r["bid_size"], r["ask_size"], depth]))
    snap = book["snap"]
    levels = [[[int(p), int(s)] for p, s, sd in zip(book["price"][snap], book["size"][snap], book["side"][snap]) if sd == k] for k in (0, 1)]
    msgs.append((int(book["recv"][snap][0]), 4, ["snapshot", int(book["ts"][snap][0]), int(book["recv"][snap][0]), *levels]))
    msgs += [(int(book["recv"][k]), 4, ["delta", int(book["ts"][k]), int(book["recv"][k]), int(book["side"][k]), int(book["price"][k]), int(book["size"][k])])
             for k in np.nonzero(~snap)[0]]
    order = sorted(range(len(msgs)), key=lambda k: msgs[k][:2])   # stable: book rows keep their order

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({
        "open_us": OPEN, "strike": STRIKE, "events": n, "rows": rows.tolist(), "orders": ORDERS, "delay_ms": DELAY_MS,
        "channels": cfg.channels, "context": cfg.context, "globals": cfg.globals, "messages": [msgs[k][2] for k in order]}))
    with a.out.with_suffix(".bin").open("wb") as f:
        for k in range(len(rows)):
            for v in (events[k], glob[k], feats[k]):
                f.write(v.numpy().astype("<f4").tobytes())
    live = cols["live"].mean(0)
    print(f"{a.out}: {len(msgs):,} messages, {n:,} touch events, {len(rows)} sampled; spot live {live[0]:.2f}, futures live {live[1]:.2f}, "
          f"bid {int(e['bid'].min())}-{int(e['bid'].max())}")


if __name__ == "__main__":
    main()
