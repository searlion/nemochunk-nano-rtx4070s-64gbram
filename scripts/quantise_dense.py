#!/usr/bin/env python3
"""Write the weights a manifest wants in another form than the checkpoint's.

A profile with `dense_q8` stores the weights of its matrix products as one byte
a value plus one exponent byte per row per 32 inputs:

    W[r][c] = value(code[r][c]) * 2^(exp[r][c // 32] - 127)      (exp 0: a zero block)

- `e4m3`: `value` is an FP8 E4M3 number. Used for the layers the reference
  itself serves in FP8 (they ship a `.qscale_weight` of power-of-two scales).
  This form is exact: the script checks every value against the definition
  `round_e4m3(w / scale) * scale` and stops on the first difference.
- `int8`: `value` is an integer in [-127, 127], the exponent the smallest that
  fits the block's largest magnitude. Used for the layers the reference keeps
  in BF16; this one rounds, and the script reports by how much.

A profile with `expert_cols` stores the second matrix of every routed expert by
columns, so that a product can skip the columns whose input is zero: the same
4-bit codes and scales in another order, exactly.

    weights [hidden, latent / 2]   low nibble: the even row
    scales  [hidden / 32, latent]

The manifest names what it needs in its buffers' `bind` entries,
`q8:<kind>:<stem>|<stem>...:codes` and `...:exps`, and `cols:<stem>`. The output
directory holds links to the checkpoint's own files plus `nemo-q8.safetensors`
and `nemo-cols.safetensors`, and is used in place of the checkpoint directory
from then on (the two files are only read by `kern-edge pack`):

    python scripts/gen.py --profile agent_q8 --checkpoint "$NEMO_CKPT" --no-verify
    python scripts/quantise_dense.py --manifest artifacts/manifests/*/agent_q8.json \\
        --checkpoint "$NEMO_CKPT" --out "$KERN_EDGE_SPILL_DIR/ckpt-q8"
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT_NAME = "nemo-q8.safetensors"
COLS_NAME = "nemo-cols.safetensors"
ROWS_AT_A_TIME = 8192


def e4m3_values() -> np.ndarray:
    """The 127 non-negative E4M3 values in code order (0x7F is NaN)."""
    codes = np.arange(127)
    e, m = codes >> 3, codes & 7
    return np.where(e == 0, m * 2.0**-9, (8 + m) * 2.0 ** (e - 10.0))


def e4m3_encode(t: np.ndarray) -> np.ndarray:
    """E4M3 code of `t` rounded to the nearest value, ties to the even code, saturating at 448."""
    vals = e4m3_values()
    mids = (vals[1:] + vals[:-1]) / 2
    a = np.minimum(np.abs(t.astype(np.float64)), 448.0)
    code = np.searchsorted(mids, a, side="left")
    tie = a == mids[np.minimum(code, 125)]
    code = (code + (tie & (code % 2 == 1))).astype(np.uint8)
    return np.where(np.signbit(t) & (code != 0), code | 0x80, code).astype(np.uint8)


def decode(codes: np.ndarray, exps: np.ndarray, kind: str) -> np.ndarray:
    """The weights a kernel reads from `codes` [n, k] and `exps` [n, k // 32], as float32."""
    if kind == "int8":
        value = codes.view(np.int8).astype(np.float32)
    else:
        mag = e4m3_values().astype(np.float32)[np.minimum(codes & 0x7F, 126)]
        value = np.where(codes & 0x80, -mag, mag)
    scale = np.where(exps == 0, 0.0, 2.0 ** (exps.astype(np.float64) - 127.0)).astype(np.float32)
    return value * np.repeat(scale, 32, axis=1)


def quantise_e4m3(w: np.ndarray, qscale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`w` [n, k] float32 and its power-of-two block scales [n, k // 32]."""
    mant, exp = np.frexp(qscale.astype(np.float64))
    live = qscale != 0
    if not ((mant[live] == 0.5).all() and (qscale[live] > 0).all()):
        raise SystemExit("a qscale_weight entry is not a positive power of two")
    exps = np.where(live, exp - 1 + 127, 0)
    if exps.min() < 0 or exps.max() > 254:
        raise SystemExit("a qscale_weight exponent is out of range")
    scale = np.repeat(qscale, 32, axis=1)
    if w[scale == 0].any():
        raise SystemExit("a block with a zero scale holds non-zero weights")
    codes = e4m3_encode(np.divide(w, scale, out=np.zeros_like(w), where=scale != 0))
    return codes, exps.astype(np.uint8)


def quantise_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, k = w.shape
    amax = np.abs(w).reshape(n, k // 32, 32).max(axis=2).astype(np.float64)
    live = amax > 0
    # The smallest power of two s with amax / s <= 127.
    e = np.ceil(np.log2(np.where(live, amax, 1.0) / 127.0)).astype(np.int64)
    e += np.where(live, amax, 0.0) / 2.0**e > 127.0
    e -= np.where(live, amax, 1.0) / 2.0 ** (e - 1) <= 127.0
    exps = np.where(live, e + 127, 0)
    if exps.min() < 0 or exps.max() > 254:
        raise SystemExit("a weight block's exponent is out of range")
    scale = np.repeat(np.where(live, 2.0**e, 1.0), 32, axis=1)
    codes = np.rint(w / scale)
    assert np.abs(codes).max() <= 127
    return codes.astype(np.int8).view(np.uint8), exps.astype(np.uint8)


def round_e4m3_reference(t: np.ndarray) -> np.ndarray:
    """round_e4m3 of the kernels and the oracle, written from its definition (not from the code table)."""
    v = np.clip(t.astype(np.float64), -448.0, 448.0)
    _, e = np.frexp(np.abs(v))
    q = 2.0 ** (np.maximum(e - 1, -6) - 3.0)
    return np.where(v == 0, 0.0, np.rint(v / q) * q)


class Shards:
    def __init__(self, directory: Path) -> None:
        self.tensors: dict[str, tuple[Path, str, list[int], int]] = {}
        for path in sorted(directory.glob("*.safetensors")):
            if path.name in (OUT_NAME, COLS_NAME):
                continue
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, meta in header.items():
                self.tensors[name] = (path, meta["dtype"], meta["shape"], 8 + n + meta["data_offsets"][0])

    def rows(self, name: str, dtype: str, first: int, count: int) -> np.ndarray:
        path, have, shape, offset = self.tensors[name]
        if have != dtype or len(shape) != 2:
            raise SystemExit(f"`{name}` is {have} {shape}, expected a {dtype} matrix")
        width = {"BF16": 2, "F32": 4}[dtype]
        raw = np.fromfile(path, dtype=np.uint16 if dtype == "BF16" else np.float32, count=count * shape[1], offset=offset + first * shape[1] * width)
        raw = raw.reshape(count, shape[1])
        return (raw.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else raw

    def packed(self, name: str) -> np.ndarray:
        path, have, shape, offset = self.tensors[name]
        if have != "U8" or len(shape) != 2:
            raise SystemExit(f"`{name}` is {have} {shape}, expected a packed U8 matrix")
        return np.fromfile(path, dtype=np.uint8, count=shape[0] * shape[1], offset=offset).reshape(shape)


def flip_nibbles(w: np.ndarray) -> np.ndarray:
    """A matrix of two 4-bit values a byte, low nibble first, transposed: its own inverse."""
    values = np.empty((w.shape[0], 2 * w.shape[1]), np.uint8)
    values[:, 0::2] = w & 15
    values[:, 1::2] = w >> 4
    t = np.ascontiguousarray(values.T)
    return t[:, 0::2] | (t[:, 1::2] << 4)


def write_columns(shards: Shards, stems: list[str], path: Path) -> int:
    """`cols:<stem>` = [weights by columns | scales by columns] of each stem, checked against the original."""

    def record(stem: str) -> np.ndarray:
        w, s = shards.packed(f"{stem}.weight"), shards.packed(f"{stem}.weight_scale")
        t = flip_nibbles(w)
        if not np.array_equal(flip_nibbles(t), w):
            raise SystemExit(f"`{stem}`: the column form does not give the matrix back")
        return np.concatenate([t.reshape(-1), np.ascontiguousarray(s.T).reshape(-1)])

    size = record(stems[0]).size
    header = {f"cols:{stem}": {"dtype": "U8", "shape": [size], "data_offsets": [i * size, (i + 1) * size]} for i, stem in enumerate(stems)}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-(8 + len(blob)) % 4096)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as f, ThreadPoolExecutor() as pool:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for first in range(0, len(stems), 64):
            for r in pool.map(record, stems[first : first + 64]):
                if r.size != size:
                    raise SystemExit("the experts differ in size")
                f.write(r.tobytes())
            print(f"  columns: {min(first + 64, len(stems))} of {len(stems)} experts", file=sys.stderr, flush=True)
    os.replace(tmp, path)
    return size * len(stems)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="directory to create: links to the checkpoint plus the new file")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    wanted: dict[str, tuple[str, list[str], list[int]]] = {}
    columns: list[str] = []
    for name, b in sorted(manifest["buffers"].items()):
        bind = b.get("bind") or []
        columns += [x.removeprefix("cols:") for x in bind if x.startswith("cols:")]
        if len(bind) == 1 and bind[0].startswith("q8:") and bind[0].endswith(":codes"):
            _, kind, stems, _ = bind[0].split(":")
            wanted[bind[0][: -len(":codes")]] = (kind, stems.split("|"), b["shape"])
    if not wanted:
        raise SystemExit(f"{args.manifest} asks for no one-byte weights (profile without dense_q8?)")
    shards = Shards(args.checkpoint)

    header: dict[str, dict] = {}
    offset = 0
    for base, (_, _, (n, k)) in wanted.items():
        for suffix, shape in (("codes", [n, k]), ("exps", [n, k // 32])):
            size = shape[0] * shape[1]
            header[f"{base}:{suffix}"] = {"dtype": "U8", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-(8 + len(blob)) % 8)

    args.out.mkdir(parents=True, exist_ok=True)
    for src in sorted(args.checkpoint.iterdir()):
        dst = args.out / src.name
        if src.name not in (OUT_NAME, COLS_NAME) and not dst.exists():
            os.symlink(src.resolve(), dst)
    tmp = args.out / (OUT_NAME + ".part")
    stats = {"e4m3": [0, 0], "int8": [0, 0]}
    err2 = ref2 = 0.0
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for base, (kind, stems, (n, k)) in wanted.items():
            codes_all, exps_all = [], []
            for stem in stems:
                rows = shards.tensors[f"{stem}.weight"][2][0]
                for first in range(0, rows, ROWS_AT_A_TIME):
                    count = min(ROWS_AT_A_TIME, rows - first)
                    w = shards.rows(f"{stem}.weight", "BF16", first, count)
                    if kind == "e4m3":
                        qscale = shards.rows(f"{stem}.qscale_weight", "F32", first, count)
                        codes, exps = quantise_e4m3(w, qscale)
                        scale = np.repeat(qscale, 32, axis=1).astype(np.float64)
                        want = round_e4m3_reference(np.divide(w, scale, out=np.zeros(w.shape), where=scale != 0)) * scale
                        if not np.array_equal(decode(codes, exps, kind).astype(np.float64), want):
                            raise SystemExit(f"`{stem}`: the one-byte form differs from round_e4m3(w / scale) * scale")
                    else:
                        codes, exps = quantise_int8(w)
                        d = decode(codes, exps, kind).astype(np.float64) - w
                        err2 += float((d * d).sum())
                        ref2 += float((w.astype(np.float64) ** 2).sum())
                    codes_all.append(codes)
                    exps_all.append(exps)
            codes, exps = np.concatenate(codes_all), np.concatenate(exps_all)
            if list(codes.shape) != [n, k]:
                raise SystemExit(f"`{base}`: the checkpoint gives {list(codes.shape)}, the manifest wants {[n, k]}")
            stats[kind][0] += 1
            stats[kind][1] += codes.size
            f.seek(8 + len(blob) + header[f"{base}:codes"]["data_offsets"][0])
            f.write(codes.tobytes())
            f.seek(8 + len(blob) + header[f"{base}:exps"]["data_offsets"][0])
            f.write(exps.tobytes())
            print(f"  {base}: {n} x {k}", file=sys.stderr, flush=True)
    os.replace(tmp, args.out / OUT_NAME)
    report = {
        "out": str(args.out),
        "exact_fp8": {"matrices": stats["e4m3"][0], "values": stats["e4m3"][1], "differences": 0},
        "int8": {"matrices": stats["int8"][0], "values": stats["int8"][1], "relative_rms_error": (err2 / ref2) ** 0.5 if ref2 else 0.0},
        "bytes": offset,
        "experts_by_columns": {"matrices": len(columns), "bytes": write_columns(shards, columns, args.out / COLS_NAME) if columns else 0},
    }
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
