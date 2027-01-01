"""Compare what the engine fed the model live, and got back, with PyTorch on the same inputs.

    CHUD_DUMP=/tmp/dump.bin ./target/release/engine engine.toml          # appends one run every 10 s
    uv run --project ../chud-money-predictor python tools/compare_dump.py weights/hf /tmp/dump.bin [weights/golden_mid.bin]

Prints the largest difference in the scores, and the range of every input group in the newest row next to its
range in a synthetic market from `golden_features.py` (whose inputs the predictor built), to show up an input
that is live in the wrong units.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from export import safetensors  # noqa: E402

from chud_predictor.model import ModelConfig  # noqa: E402
from chud_predictor.orders import OrderModel, encoder  # noqa: E402

GROUPS = [(0, "level prices"), (20, "level sizes"), (40, "gap"), (41, "age"), (42, "index"), (46, "flow"), (48, "spot"), (57, "spot live"), (58, "futures"), (64, "futures live"), (65, "end")]


def main() -> None:
    hf, dump = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((hf / "config.json").read_text())
    arch, keys = cfg["architecture"], ModelConfig.__dataclass_fields__
    mc = ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["inputs"].items() if k in keys})
    marks = cfg["outputs"]["value_marks"]
    model = OrderModel(encoder("transformer", mc, None, arch["width"], arch["layers"], arch["heads"]), mc, width=arch["head_width"], n_marks=len(marks), n_features=arch["order_features"], n_fill=len(cfg["outputs"]["fill_logits_ms"])).eval()
    model.load_state_dict(safetensors(hf / "model.safetensors"))
    orders, outs = 8, len(cfg["outputs"]["fill_logits_ms"]) + len(marks)
    per = mc.channels * mc.context + mc.globals + orders * arch["order_features"] + orders * outs
    raw = np.fromfile(dump, "<f4")
    raw = raw[: raw.size // per * per].reshape(-1, per)
    a, b, c = mc.channels * mc.context, mc.channels * mc.context + mc.globals, per - orders * outs
    events = torch.from_numpy(raw[:, :a].reshape(-1, mc.channels, mc.context).copy())
    glob, feats = torch.from_numpy(raw[:, a:b].copy()), torch.from_numpy(raw[:, b:c].reshape(-1, orders, arch["order_features"]).copy())
    got = raw[:, c:].reshape(-1, orders, outs)
    with torch.no_grad():
        logit, value = model.head(model.encode(events, glob), feats)
    want = torch.cat([logit, value], -1).numpy()
    print(f"{len(raw)} runs. Scores: largest difference from PyTorch {np.abs(got - want).max():.2e} on values up to {np.abs(want).max():.2f}")
    fill = 1 / (1 + np.exp(-want[:, :, 2]))
    print(f"P(fill in 1 s) by offset, mean: {fill.reshape(-1, 2, 4).mean((0, 1)).round(3)}")
    for k, name in enumerate(marks):
        v = want[:, :, outs - len(marks) + k]
        print(f"value {name:>4}: mean {v.mean():6.2f}  min {v.min():6.2f}  max {v.max():6.2f} cents")

    golden = None
    if len(sys.argv) > 3:
        g = np.fromfile(sys.argv[3], "<f4")
        meta = json.loads(Path(sys.argv[3]).with_suffix(".json").read_text())
        gper = a + mc.globals + len(meta["orders"]) * arch["order_features"]
        golden = g.reshape(-1, gper)
    ev = events.numpy()
    print(f"\n{'input group':<14}{'live min':>10}{'mean':>9}{'max':>9}" + (f"   |{'synthetic min':>14}{'mean':>9}{'max':>9}" if golden is not None else ""))
    rows = [(name, ev[:, lo:hi], None if golden is None else golden[:, :a].reshape(-1, mc.channels, mc.context)[:, lo:hi]) for (lo, name), (hi, _) in zip(GROUPS, GROUPS[1:])]
    rows.append(("globals", glob.numpy(), None if golden is None else golden[:, a:b]))
    rows.append(("order features", feats.numpy(), None if golden is None else golden[:, b:]))
    for name, x, y in rows:
        line = f"{name:<14}{x.min():10.3f}{x.mean():9.3f}{x.max():9.3f}"
        if y is not None:
            line += f"   |{y.min():14.3f}{y.mean():9.3f}{y.max():9.3f}"
        print(line)
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("\nnewest row of the last run, channels 40-64:", ev[-1, 40:, -1])
    print("globals of the last run:", glob.numpy()[-1])
    print("order features, yes bid at the best price:", feats.numpy()[-1, 0])


if __name__ == "__main__":
    main()
