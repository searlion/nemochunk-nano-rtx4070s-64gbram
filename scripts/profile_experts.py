#!/usr/bin/env python3
"""Count how often each routed expert is selected, from a `kern-edge run` dump.

Run the model on representative text with the router's mailbox dumped after
every publish call (this script prints the flag to pass), then feed the dump
directory here. Writes per-layer selection counts, which `scripts/gen.py` can
use to choose experts to keep resident in VRAM. Standard library only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, help="Manifest to read the publish call labels from")
    ap.add_argument("--print-flag", action="store_true", help="Print the --dump-after-call value for `kern-edge run` and exit")
    ap.add_argument("--dump", type=Path, action="append", default=[], help="A `--dump-tensors` directory (repeatable)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    top_k = int(manifest["moe"]["top_k"])
    n_exp = int(manifest["moe"]["num_experts_per_layer"])
    labels = [c["label"] for c in manifest["programs"]["decode"]["calls"] if c["op"] == "moe_publish"]
    if args.print_flag:
        print(",".join(f"{label}:mb.ids" for label in labels))
        return
    counts = {label.split(".")[0]: [0] * n_exp for label in labels}
    tokens = 0
    pat = re.compile(r"_c\d+_(b\d+)\.publish_mb\.ids$")
    for dump in args.dump:
        meta = json.loads((dump / "metadata.json").read_text(encoding="utf-8"))
        seen = 0
        for t in meta["tensors"]:
            m = pat.search(t["name"])
            if not m:
                continue
            ids = struct.unpack(f"<{top_k}i", (dump / t["file"]).read_bytes()[: 4 * top_k])
            for e in ids:
                counts[m.group(1)][e] += 1
            seen += 1
        tokens += seen // max(len(labels), 1)
    total = sum(sum(c) for c in counts.values())
    flat = sorted((c for row in counts.values() for c in row), reverse=True)
    coverage = {}
    for share in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5):
        n = int(len(flat) * share)
        coverage[f"top_{share:g}"] = round(sum(flat[:n]) / max(total, 1), 4)
    summary = {"tokens": tokens, "selections": total, "experts": len(flat), "never_used": sum(1 for c in flat if c == 0), "coverage_by_share_of_experts": coverage}
    print(json.dumps(summary))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "counts": counts}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
