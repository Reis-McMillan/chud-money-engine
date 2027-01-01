"""Write an order model's weights, and a reference input/output pair, in the engine's binary format.

    uv run --project ../chud-money-predictor python tools/export.py --run ../chud-money-predictor/data/runs/q5_transformer weights/q5
    uv run --project ../chud-money-predictor python tools/export.py --random M weights/random_m
    uv run --project ../chud-money-predictor python tools/export.py --hf weights/hf weights/release

Writes `<out>.weights` and `<out>.ref`. Only the transformer encoder is supported. Both files are
`CHUDW001`, a u64 header length, a JSON header and then little-endian float32 data. The header holds
`config` and `tensors`: name -> shape and offset (in floats) into the data.

The reference is computed in float32 on the CPU, the precision the kernels run at (training ran under
bfloat16 autocast, which is coarser).
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from chud_predictor.model import ModelConfig
from chud_predictor.orders import ORDER_FEATURES, SIZED_FEATURES, OrderModel, encoder, load_orders

#: encoder width, layers, heads, head width, as in scripts/sweep.py
#: fill horizons of weights that do not say theirs (the models up to 30 Dec)
FILL_MS = (100, 300, 1000, 3000, 10000)
SIZES = {"S": (128, 2, 4, 256), "M": (256, 4, 8, 384), "L": (384, 6, 8, 512), "XL": (512, 8, 8, 768)}


def write(path: Path, config: dict, tensors: dict[str, np.ndarray]) -> None:
    index, at = {}, 0
    for name, v in tensors.items():
        index[name] = {"shape": list(v.shape), "offset": at}
        at += v.size
    header = json.dumps({"config": config, "tensors": index}).encode()
    with path.open("wb") as f:
        f.write(b"CHUDW001" + struct.pack("<Q", len(header)) + header)
        for v in tensors.values():
            f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())


def safetensors(path: Path) -> dict[str, torch.Tensor]:
    """The float32 tensors of a safetensors file (a u64 header length, a JSON index, then the data)."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for name, t in json.loads(raw[8 : 8 + n]).items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            raise SystemExit(f"{name} is {t['dtype']}, not float32")
        lo, hi = t["data_offsets"]
        out[name] = torch.from_numpy(np.frombuffer(raw, "<f4", (hi - lo) // 4, 8 + n + lo).reshape(t["shape"]).copy())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="a training run's folder")
    src.add_argument("--hf", type=Path, help="a folder holding the released config.json and model.safetensors")
    src.add_argument("--random", choices=list(SIZES), help="random weights of this size, for testing the kernels")
    ap.add_argument("--extras", nargs="*", default=["seen", "flow", "spot", "perp"], help="input groups of a --random model")
    ap.add_argument("--checkpoint", default="best.pt", help="file in --run: best.pt, or last.pt for a run with no days held back")
    ap.add_argument("--orders", type=int, default=20, help="orders in the reference pair")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    torch.manual_seed(0)
    if a.run:
        model = load_orders(a.run / a.checkpoint, device="cpu")
        saved = torch.load(a.run / a.checkpoint, map_location="cpu", weights_only=True)
        train = {k: saved["config"].get(k) for k in ("arch", "marks_s", "hold_s", "sized", "train", "seed")} | {"step": saved.get("step")}
        fill_ms = list(saved["config"].get("fill_ms") or FILL_MS)
        if saved["config"].get("head_experts") or saved["config"].get("block_experts"):
            raise SystemExit("mixtures of experts are not implemented in the kernels")
        if train["arch"] != "transformer":
            raise SystemExit(f"only the transformer encoder is supported, not {train['arch']!r}")
    elif a.hf:
        cfg = json.loads((a.hf / "config.json").read_text())
        arch, keys = cfg["architecture"], ModelConfig.__dataclass_fields__
        if arch["encoder"] != "transformer":
            raise SystemExit(f"only the transformer encoder is supported, not {arch['encoder']!r}")
        mc = ModelConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["inputs"].items() if k in keys})
        model = OrderModel(
            encoder("transformer", mc, None, arch["width"], arch["layers"], arch["heads"]), mc,
            width=arch["head_width"], n_marks=len(cfg["outputs"]["value_marks"]), n_features=arch["order_features"],
            n_fill=len(cfg["outputs"]["fill_logits_ms"]),
        ).eval()
        fill_ms = list(cfg["outputs"]["fill_logits_ms"])
        model.load_state_dict(safetensors(a.hf / "model.safetensors"))
        train = {k: cfg["training"].get(k) for k in ("arch", "marks_s", "hold_s", "sized", "train", "seed", "step", "git")}
    else:
        w, layers, heads, hw = SIZES[a.random]
        mc = ModelConfig.with_inputs(tuple(a.extras))
        model = OrderModel(encoder("transformer", mc, None, w, layers, heads), mc, width=hw).eval()
        # Trained values are not at their initial ones: move every parameter, the zero-initialised output most of all.
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.add_(torch.randn_like(p) * (0.05 if p.dim() > 1 else 0.2))
        train, fill_ms = {"random": a.random}, list(FILL_MS)

    mc, enc = model.cfg, model.enc
    d = enc.norm.normalized_shape[0]
    config = {
        "channels": mc.channels, "globals": mc.globals, "context": mc.context, "extras": list(mc.extras),
        "width": d, "layers": len(enc.blocks), "heads": enc.blocks[0].heads, "head_width": model.pool.out_features,
        "features": model.n_features, "fills": model.n_fill, "marks": model.n_marks, "fill_ms": fill_ms, "training": train,
    }
    assert model.n_features in (ORDER_FEATURES, SIZED_FEATURES) and model.n_fill == len(fill_ms)
    weights = {n: v.float().numpy() for n, v in model.state_dict().items()}

    events = torch.randn(1, mc.channels, mc.context)
    glob = torch.randn(1, mc.globals)
    orders = torch.randn(1, a.orders, model.n_features)
    with torch.no_grad():
        z = model.encode(events, glob)
        logit, value = model.head(z, orders)
    ref = {"events": events[0], "glob": glob[0], "orders": orders[0], "z": z[0, 0], "out": torch.cat([logit, value], -1)[0]}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out.with_suffix(".weights"), config, weights)
    write(a.out.with_suffix(".ref"), config, {k: v.numpy() for k, v in ref.items()})
    print(f"{a.out}: {sum(v.size for v in weights.values()) / 1e6:.2f}M parameters, config {config}")


if __name__ == "__main__":
    main()
