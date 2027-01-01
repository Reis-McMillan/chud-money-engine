# chud-money-engine

Live trading service for the Kalshi BTC 15-minute market, driven by the order model trained in
`chud-money-predictor`: the model as CUDA kernels, its inputs built live from the feeds, the quoting policy,
order handling, and a systemd unit. It trades on paper unless told twice to trade for real.

## Inference

`cuda/model.cu` is the order model (transformer encoder plus per-order head) as hand-written CUDA kernels.
They are captured once into two CUDA graphs and replayed per book state:

- **full**: copy inputs in, encode the book, score the candidate orders, copy scores out
- **head**: score a new set of orders against the book already encoded

Nearly all the arithmetic is matrix products, and one kernel, `gemm`, does them all on the tensor cores:
half-precision inputs and weights, float32 sums. Activations are laid out (time, width), which makes each
convolution a plain matrix product too. The rest is small: `groupnorm`, `layernorm`, `attention`, a float32
`linear` for three tiny layers, and glue. Residual streams, norms and attention scores stay float32.

`src/lib.rs` wraps them: `Model::load`, write into `events()`, `glob()` and `orders()`, call `run()` or
`run_head()`, read `out()` (per order: fill logits, then values in cents). Batch size is one.

Measured on the Tesla T4, 20 orders per run, 5,000 runs:

| Weights | Parameters | Full graph, p50 / p99.9 | Head graph, p50 | Largest difference from PyTorch |
|---|---|---|---|---|
| Released model (L: 384 wide, 6 layers) | 14.0M | 0.51 / 0.53 ms | 0.03 ms | 0.003 on scores up to 12.7 |
| Random M (256 wide, 4 layers) | 4.8M | 0.29 / 0.31 ms | 0.03 ms | 0.001 on scores up to 1.3 |

The comparison is against PyTorch in float32 on the CPU, on random inputs, not recorded books. The first
version of the kernels, all float32 and without tensor cores, took 3.35 ms for L and matched to 3e-6.

`check` also prints the time per kind of kernel (`Model::profile`), which is where to look before tuning further.

## Features

`src/features.rs` builds the model's inputs live, from feed messages already parsed:

- `series::World` holds what is shared between markets, in order of arrival: BRTI (`index.push`) and the
  Coinbase spot and futures quotes (`spot.push`, `perp.push`; `book::SpotBook` turns Coinbase book messages
  into quotes with depth).
- `features::Market` is one Kalshi market: `snapshot`, `delta` and `trade` update its book and its last 256
  touch events; `render` writes the model's `events` and `glob`; `order_features` writes one candidate
  order's inputs.

A touch event is the book after an exchange millisecond that changed the best bid or ask. Live, the newest
millisecond may not be over, so its row is pending: it can be scored at once and is redone if more of that
millisecond arrives.

`tools/golden_features.py` makes random markets and runs the predictor's own code on them (`touch_events`,
`dataset.columns`, `extra_columns`, `Quotes.load`, `Store.inputs`, `order_features`); `check_features`
replays the same messages through the Rust code and compares. On six markets, 900 sampled rows, every input
agrees to 1e-5 except about one value in ten thousand, which differs by one float16 rounding step: the cache
stored float16, and numpy's logarithm and Rust's can differ in the last bit. `render` takes 15 µs.

This is checked on synthetic data only: there is no recorded day on this machine.

What differs live from training, by construction:

- **Trades**: training counted a trade towards the event of its own millisecond. Live it counts there only if
  it arrives before that event is final; otherwise it goes to the next event.
- **Index history**: the volatility inputs are a five-minute window of BRTI. After a start the engine has
  none, so a market is not quoted until five minutes of BRTI have arrived (`Market::warm`).
- Only the released model's input set (all four extra groups) is implemented.

## Use

```bash
export CUDA_HOME=/usr/local/cuda-13.5
cargo build --release

# The released weights: config.json and model.safetensors from the Hugging Face repository
# reismcmillan/kxbtc15m-order-model (private; needs HF_TOKEN), saved into weights/hf/
uv run --project ../chud-money-predictor python tools/export.py --hf weights/hf weights/release

# or a training run's checkpoint, or random weights
uv run --project ../chud-money-predictor python tools/export.py --run ../chud-money-predictor/data/runs/full_l --checkpoint last.pt weights/full_l
uv run --project ../chud-money-predictor python tools/export.py --random M weights/random_m

./target/release/check weights/release       # compares with PyTorch, then times both graphs

# the live features against the predictor's
uv run --project ../chud-money-predictor python tools/golden_features.py weights/golden_mid
uv run --project ../chud-money-predictor python tools/golden_features.py --tail weights/golden_tail
./target/release/check_features weights/golden_mid weights/golden_tail
```

## The service

`src/bin/engine.rs`. Network tasks parse messages and pass them, in order of arrival, to one thread that owns
the books, the model and our orders.

| Module | What it does |
|---|---|
| `kalshi.rs` | Request signing and the authenticated websocket |
| `feed.rs` | Kalshi book, trades and BRTI (`cfbenchmarks_value_5hz`, on the market data socket; five values a second, as in the training data); our orders and fills (`user_orders`, `fill`); Coinbase spot and futures (`level2`, `ticker`); REST: open markets, balance, positions, resting orders, create and cancel |
| `policy.rs` | The ladder entry and peak exit of the predictor's backtest |
| `own.rs` | Our orders per market: one resting buy a side, position, lots by age, an estimate of the queue ahead |
| `config.rs` | The TOML settings |
| `record.rs` | The SQLite record of every log line, written off the trading thread |

**Per touch event** the engine applies everything that has arrived, then scores eight new orders (each side
at the best price and one to three ticks behind) in one run of the model. An entry rests where
P(fill within 1 s) x (value after selling 5 s later) is highest, if positive; with `place`, it is first sent
only at that gain, and with `band` only while the yes mid is inside it. A side that would reduce the
position rests instead where P(fill) x (value against the mid 1 s later) is highest, for the size held. An
order keeps its price until another beats it by 10 %, and is cancelled when its price is no longer wanted.
An order at the wanted price that is larger than wanted is decreased, which keeps its place; a smaller one
is left as it is. Every event the model can score is scored, in or out of the quoting window, so that these
prices carry over as they did in the replay.
Contracts held longer than `max_hold_s` are sold into the book with an immediate-or-cancel, reduce-only
order, after our own orders are cancelled. These are the rules of `strategy.exit_prices` and `rust/src/sim.rs`
in the predictor.

**No quoting** in a market's first 30 s and last 60 s, with a one-sided book, before 256 touch events, while
the index is stale, while Coinbase spot is stale, while market data or the user feed is down, or on news
older than `max_lag_ms`. A gap in a feed's sequence numbers drops the connection; the book starts again from
the next snapshot.

**Safeguards**

- Orders are post-only. Our client order IDs start with `ce-`.
- Every 15 s the engine compares its orders with the exchange's list: an order of ours it does not know is
  cancelled; an order it thinks rests but is twice not listed is forgotten. The exchange's positions replace
  ours at the start and after the user feed reconnects.
- A token bucket keeps writes under the tier's limit; cancels can always spend, creates leave room for two
  cancels.
- `max_loss_usd` (session profit, and the account's balance plus positions since the start),
  `min_balance_usd`, `max_orders_per_market`, `max_position`. Past a loss limit the engine cancels, stops
  quoting for good and says `HALTED`; it still sells what it holds when `max_hold_s` runs out.
- SIGTERM or Ctrl-C: cancel everything resting, report what is left, exit.

**Paper mode** (the default) runs the same code and sends nothing. A paper order or cancel takes effect
`paper.round_trip_ms` (60) after the exchange's time of the event that caused it; an order that would cross
then is rejected. It joins the back of the queue at its price and fills as public trades at that price use up
what was ahead; a trade through its price fills it; cancellations ahead of it do not move it up (the replay's
pessimistic queue). An order whose cancel has not landed can still fill. A forced sale walks down the bids
and pays the taker fee.

### Settings for the model of 1 Jan 2027

The predictor's `scripts/regimes.py` (variant `base`, seed 0) and `scripts/search_rules.py`, chosen on 17-29 Dec and
replayed on 30-31 Dec. The weights have four fill horizons (250, 500, 750, 1000 ms) and six values (the mid 1 to 5 s
after the fill, then `exit5`); there is no `out5`. The engine reads both counts from the weights. The defaults of
`[policy]` and `deploy/engine.example.toml` are these settings.

| Replay | Engine |
|---|---|
| Weights `data/regimes/hf`, the Hugging Face release | `tools/export.py --hf`, then `check` |
| Entry: gain = P(fill in 0.5 s) x value at `exit5`, margin 0.2 | `fill = 1`, `entry_mark = 5`, `margin = 0.2` (defaults) |
| Exit: gain = P(fill in 0.5 s) x value at `1s` | `exit_mark = 0` (default) |
| No quoting in the first 30 s and the last 10 s (the model is trained to 5 s before the close) | `skip_first_s = 30`, `skip_last_s = 10` (defaults) |
| Round trip, placing gain, band, order limit, size | as for the model of 30 Dec, below |

A settings file written for the model of 30 Dec that sets `fill`, `entry_mark`, `margin` or `skip_last_s` itself keeps
its own values, and they mean something else with these weights: `fill = 2` is now 750 ms and `entry_mark = 4` is the
mid 5 s after the fill. The weights of 30 Dec still load; they need `fill = 2`, `entry_mark = 4` or `5`, `margin = 0.1`
and `skip_last_s = 60` written out.

Checked on the predictor's machine (H100, kernels built for it with `-arch=sm_90`): the exported weights agree with
PyTorch to 0.008 on the encoded book (values up to 26.5) and 0.004 on the scores (up to 6.6), and the policy tests
pass. Not run: the service itself, on paper or live, with these weights and settings.

### Settings for the retrained model (30 Dec 2026)

The predictor's `docs/retrain-2026-12-30.md`, chosen on 17-29 Dec: `scripts/retrain_live.py` with
`Scenario(1, 2, queue, max_hold_s=5)` and the policy `ladder @out5 >0 fill<1s place 0.5 in 100-900 exit peak @1s`.
`deploy/engine.example.toml` held these until 1 Jan; its defaults are now those of the model above.

| Replay | Engine |
|---|---|
| Weights `data/live_retrain/hf` (six values; `out5` is still the fifth) | `tools/export.py --hf`, then `check` |
| Model told a 3 ms round trip (trained on 1 to 20) | `delay_ms = 3`, `paper.round_trip_ms = 3` |
| An entry is sent at a gain of 0.5 ($0.001) and kept above zero | `place = 0.05` (cents) |
| No entry while the mid is outside 10 to 90 cents; exits unaffected | `band = [10.0, 90.0]` |
| No limit on entry orders a market | `max_orders_per_market = 0` |
| Size 10, largest position 100 | `size`, `max_position` (example: 1, 10; never replayed at one contract) |

Checked on the predictor's machine (H100, kernels built for it): the exported weights agree with PyTorch to
0.003, the live features match the predictor's branch `live-retrain`, and the policy tests pass. Not run: the
service itself, on paper or live, with these weights and settings.

### Settings of the predictor's replays (the release of 28 Dec)

The large model was scored in `scripts/sweep.py` (validation week, 22-28 Nov) with `backtest.Scenario(30, 30,
queue, max_hold_s=5)` and the policy `ladder @out5`, fills within 1 s, peak exit at the 1 s mark.

| Replay | Engine |
|---|---|
| Entry: gain = P(fill in 1 s) x value at `out5`, threshold 0, offsets 0-3, margin 0.1 | `fill = 2`, `entry_mark = 4`, `margin = 0.1` (the defaults then) |
| Exit: gain = P(fill in 1 s) x value at `1s`, for the whole position | `exit_mark = 0` (default) |
| Model told a 60 ms round trip (30 data + 30 order) | `delay_ms = 60` |
| Size 10, largest position 100; at 25, 250 | `size`, `max_position` (example: 25, 250) |
| No quoting in the first 30 s and last 60 s, or with a one-sided book | the same |
| Contracts held 5 s are sold into the book, whatever the price | `max_hold_s = 5`; the sale reaches at most `flatten_ticks` (5) below the best bid |
| Order at the wanted price kept and decreased, never topped up | the same |
| Orders take effect 60 ms after the event | paper: `paper.round_trip_ms = 60`; live: the real 5 to 10 ms |
| Queue: matched and pessimistic | paper: pessimistic |

Where the engine differs on purpose:

- **Forced sale.** The replay cancelled only the closing order and sold through any price. Live, our own bid
  on the side being sold would stop the sale (self-trade prevention), so both orders are cancelled first and
  quoting resumes after the sale; and the sale has a price limit (`flatten_ticks = 0` removes it).
- **Latency.** Live orders arrive sooner than the replay's 60 ms while the model is still told 60. Telling it
  the real figure (`delay_ms = 10`) is inside its training range of 10 to 110 but was never replayed.
- **Limits the replay did not have:** the write-rate bucket, `max_orders_per_market` (unless 0), `max_loss_usd`,
  `max_lag_ms`, and no quoting while the index or Coinbase is stale.
- A reconnect wiped the replay's orders; live they stay on the exchange and the engine cancels them.

**Output** is one JSON object per line on stdout: `create`, `created`, `cancel`, `fill`, `flatten`,
`market`, `market closed`, `feed up`/`down`, `HALTED`, and a `status` every 10 s with positions, profit and
the time from a message's arrival to a decision (`decide_us`) and to an order leaving (`react_us`).

**The record.** With a `[record]` section in the config, every one of those lines is also a row of the
SQLite table `events` (`at_us`, `run`, `event`, `market`, `cid`, and the line itself as JSON in `data`);
`run` is one start of the service and the middle of its client order IDs. `src/record.rs`: the trading
thread offers the row to a queue and goes on, and a thread of its own writes four times a second. Rows are
dropped and counted, never waited for, when the queue is full (65,536), while the disk has less than
`min_free_mb` (1,024) free, or when the database cannot be opened or written (tried again every 30 s). The
`status` line carries `record`: rows written, rows dropped and `ok`, `disk low` or `failed`. Under the unit
the database is `/var/lib/chud-engine/engine.db`.

```bash
sqlite3 /var/lib/chud-engine/engine.db "select datetime(at_us/1e6,'unixepoch'), market, json_extract(data,'$.bought'),
  json_extract(data,'$.price'), json_extract(data,'$.size'), json_extract(data,'$.market_pnl') from events where event = 'fill'"
```

A busy market's 2,000 flickering orders are about 6,000 rows, so a day can reach some 200 MB.

### Paper runs so far (29 Dec 2026, about 45 minutes over three markets)

- A message's arrival to a decision: 0.55 ms median, 1.1 ms at the 99th percentile, with the GPU to itself.
- On live inputs the kernels' scores are within 0.002 of PyTorch's (`tools/compare_dump.py`, 26 runs; set
  `CHUD_DUMP=<file>` to make the engine append one run's inputs and outputs every 10 s).
- With the market between 10 and 90 cents the model never wanted an order (about 200,000 scores): the value
  of a fill sold 5 s later sat between -3.0 and -2.3 cents, mostly the taker fee. It quoted once a market
  reached the last few cents, where the fee is small: 161 paper orders and one round trip (+$0.025) in the
  last three minutes of one market.
- Wanted orders flicker: most paper orders were cancelled within 20 ms of being sent, as the gain crossed
  zero and back. The simulator did the same. Live, each such pair costs 12 write tokens. The account is
  on the Advanced tier (300 a second, bucket of 900, since 29 Dec 2026), which covers the bursts seen so far.

### Live run (29 Dec 2026, 35 minutes, one contract)

209 orders, 207 accepted, one maker fill and one forced sale, +$0.23, flat at the end. Creates, cancels,
fills, positions, netting and the forced sale behaved as coded. Orders reached Kalshi's engine about 0.5 ms
after sending. Three faults were found and fixed (an order re-sent at the position cap after a fill, an
instant retry of a refused order, cancels of orders the lagging order list still showed); the fixed build
has run on paper only. That run and the paper runs before it fed the model the 1 Hz BRTI channel, not the
5 Hz one it was trained on; the default is now 5 Hz. Full account and the measured figures: `../chud-money-predictor/docs/live-2026-12-29.md`.

### Deploy

```bash
cargo build --release
deploy/install.sh                         # copies the unit and an example config; starts nothing
sudoedit /etc/chud-engine/engine.toml     # key ID, sizes, limits
sudo systemctl start chud-engine          # paper
journalctl -u chud-engine -f
```

To trade for real, both: `mode = "live"` in the config, and `--live` on `ExecStart` in the unit.
`sudo systemctl stop chud-engine` cancels resting orders on the way out.

`dump` prints raw messages from any of the feeds, for when a format changes:
`./target/release/dump kalshi external-api-ws.kalshi.com <key file> <key id> 5 '<subscribe json>'`.

## Not done

- The released model's labels are 10-contract orders; it has no size input.
- It has traded for real once, at one contract (above). Still unchecked live: the decrease request, a lost
  reply, a reconnect while holding a position, a halt, and any size above one contract.
- The features are checked against the predictor on synthetic markets only; the paper run has not been
  compared with the predictor's simulator on the same hours.
- One connection per feed. The latency study found one of Kalshi's market data hosts slower at the tail than
  the other; taking the first copy from two connections is not built.
- A lost order reply is recovered by the 15 s check, not sooner.
