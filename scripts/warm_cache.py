#!/usr/bin/env python3
"""Read the routed-expert buffers of a `.kew` cache into the OS page cache.

The runtime maps the experts straight from the cache file, so a cold page cache
turns the first few hundred tokens into random disk reads (several times
slower). One sequential pass (about 45 GiB) before starting the runtime avoids
that. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

CHUNK = 64 << 20


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kew_cache", type=Path, help="Directory holding index.json and shard_*.kew")
    ap.add_argument("--prefix", default="ram.exp.", help="Warm buffers whose name starts with this (default: ram.exp.)")
    args = ap.parse_args(argv)
    index = json.loads((args.kew_cache / "index.json").read_text(encoding="utf-8"))
    spans = sorted((b["shard"], b["offset"], b["disk_bytes"]) for name, b in index["buffers"].items() if name.startswith(args.prefix))
    if not spans:
        raise SystemExit(f"No buffers named `{args.prefix}*` in {args.kew_cache}.")
    shard_files = sorted(args.kew_cache.glob("shard_*.kew"))
    total = sum(s[2] for s in spans)
    done = 0
    t0 = time.monotonic()
    for shard, offset, nbytes in spans:
        fd = os.open(shard_files[shard], os.O_RDONLY)
        try:
            os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_SEQUENTIAL)
            pos = offset
            while pos < offset + nbytes:
                got = os.pread(fd, min(CHUNK, offset + nbytes - pos), pos)
                if not got:
                    break
                pos += len(got)
            done += pos - offset
        finally:
            os.close(fd)
    secs = time.monotonic() - t0
    print(json.dumps({"buffers": len(spans), "gib": round(done / 2**30, 2), "expected_gib": round(total / 2**30, 2), "seconds": round(secs, 1), "gib_per_s": round(done / 2**30 / max(secs, 1e-9), 2)}))


if __name__ == "__main__":
    main()
