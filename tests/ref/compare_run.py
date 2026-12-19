#!/usr/bin/env python3
"""Compare a `kern-edge run --dump-tensors` directory with the NumPy oracle.

Replays the run's prompt and generated tokens through tests/ref/refmodel.py and
reports, at the last prompt token and after each decode step, how far the final
residual streams and the logits are from the oracle's.

The two never agree bit for bit: with FP8 activation quantisation a last-bit
difference in a matrix product can move a value to the next FP8 step, and the
oracle evaluated with float64 instead of float32 products already differs from
itself by 1-2% in the residual streams after 5 blocks. The pass criterion is
therefore on the output distribution (KL divergence and top-token agreement).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refmodel import Checkpoint, Model  # noqa: E402

DTYPES = {"bf16": ml_dtypes.bfloat16, "f32": np.float32, "i32": np.int32, "i64": np.int64, "u64": np.uint64}


def load(run: Path, meta: dict, name: str) -> np.ndarray | None:
    for t in meta["tensors"]:
        if t["name"] == name:
            return np.fromfile(run / t["file"], dtype=DTYPES[t["dtype"]]).reshape(t["shape"]).astype(np.float32)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--no-act-quant", dest="act_quant", action="store_false")
    ap.add_argument("--no-fp8-weights", dest="fp8_weights", action="store_false")
    ap.add_argument("--no-fp8-kv", dest="fp8_kv", action="store_false")
    ap.add_argument("--dsa-topk", type=int, default=None, help="the profile's dsa_topk override, if any")
    ap.add_argument("--max-tokens", type=int, default=1, help="the profile's prefill chunk size")
    ap.add_argument("--max-kl", type=float, default=0.05, help="fail above this KL(oracle || run), nats")
    ap.add_argument("--min-argmax-agree", type=float, default=0.9, help="fail below this share of equal top tokens")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.high_nibble_first = False
    args.conv_reversed = False

    meta = json.loads((args.run / "metadata.json").read_text())
    prompt, generated = meta["prompt_tokens"], meta["generated_tokens"]
    model = Model(Checkpoint(args.ckpt), args)
    last_block = f"block{len(model.blocks) - 1:02d}.streams"
    rows = []
    ok = True
    for pos, tok in enumerate(prompt + generated[:-1]):
        dump: dict = {}
        logits = model.step(int(tok), dump).astype(np.float64)
        if pos < len(prompt) - 1:
            continue
        tag = "prefill" if pos == len(prompt) - 1 else f"step_{pos - len(prompt)}"
        got_logits = load(args.run, meta, f"{tag}_logits")
        got_streams = load(args.run, meta, f"{tag}_streams")
        row: dict = {"pos": pos, "tag": tag}
        if got_streams is not None:
            want = dump[last_block].astype(np.float64)
            if tag == "prefill":
                # A chunked prefill dumps the whole last chunk: take its last real token.
                got_streams = got_streams.reshape(-1, *want.shape)[pos % args.max_tokens]
            diff = got_streams.reshape(want.shape) - want
            row["streams_rel_rms"] = float(np.sqrt((diff**2).mean() / (want**2).mean()))
        if got_logits is not None:
            got = got_logits.reshape(-1).astype(np.float64)
            lp_w = logits - logits.max()
            lp_w -= np.log(np.exp(lp_w).sum())
            lp_g = got - got.max()
            lp_g -= np.log(np.exp(lp_g).sum())
            row["kl"] = float((np.exp(lp_w) * (lp_w - lp_g)).sum())
            row["argmax_oracle"], row["argmax_run"] = int(logits.argmax()), int(got.argmax())
            row["top5_overlap"] = len(set(np.argsort(-logits)[:5]) & set(np.argsort(-got)[:5]))
            row["max_abs_logit_diff"] = float(np.abs(got - logits).max())
            ok &= row["kl"] <= args.max_kl
        rows.append(row)
        print(json.dumps(row), file=sys.stderr)
    scored = [r for r in rows if "kl" in r]
    agree = sum(r["argmax_oracle"] == r["argmax_run"] for r in scored) / max(len(scored), 1)
    ok &= agree >= args.min_argmax_agree
    summary = {
        "pass": bool(ok),
        "positions": len(scored),
        "max_kl": max(r["kl"] for r in scored),
        "mean_kl": sum(r["kl"] for r in scored) / max(len(scored), 1),
        "argmax_agree": agree,
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))
    if args.out:
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
