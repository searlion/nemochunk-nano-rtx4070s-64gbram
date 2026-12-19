#!/usr/bin/env python3
"""L0 operator unit tests for the starter dual-engine kernels.

Exercises:
  1. `example_cpu.so` on pure CPU via the 112-byte `KernCpuCtx` C-ABI harness
     (multi-worker `parallel_steal` + 64B-aligned `thread_scratch` + NUMA callbacks
     + optional `__abi_args_size` hook + negative ABI checks).
  2. `example_gpu.cubin` on GPU via pure-Python `ctypes` `CudaDriver`
     (`init_ram_weights`, `embed_step`, `publish_layer`, `shared_branch`, `combine_layer`, `copy_output`).
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import struct
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts"))

from _common import resolve_targets  # noqa: E402
from harness import (  # noqa: E402
    CpuAbiRunner,
    CudaDriver,
    KernCpuCtx,
    TASK_FN_TYPE,
    run_compute_sanitizer,
)


def discover_kernels_dir(
    explicit: Path | None = None,
    *,
    cpu_only: bool = False,
    gpu_only: bool = False,
) -> Path:
    if explicit is not None:
        return explicit

    def _matches(d: Path) -> bool:
        has_cpu = (d / "example_cpu.so").is_file()
        has_gpu = (d / "example_gpu.cubin").is_file()
        if cpu_only:
            return has_cpu
        if gpu_only:
            return has_gpu
        return has_cpu and has_gpu

    kroot = ROOT / "artifacts" / "kernels"
    if kroot.is_dir():
        try:
            gpu_arch, cpu_isa = resolve_targets(need_gpu=not cpu_only)
            if gpu_arch:
                preferred = kroot / f"{gpu_arch}-{cpu_isa}"
                if _matches(preferred):
                    return preferred
            if cpu_only:
                cpu_pref = kroot / f"cpu-{cpu_isa}"
                if _matches(cpu_pref):
                    return cpu_pref
                for d in sorted(p for p in kroot.iterdir() if p.is_dir() and p.name.endswith(f"-{cpu_isa}")):
                    if _matches(d):
                        return d
        except SystemExit:
            pass
        dirs = sorted(p for p in kroot.iterdir() if p.is_dir())
        for d in dirs:
            if _matches(d):
                return d
        if len(dirs) == 1:
            return dirs[0]
    raise FileNotFoundError(
        "Could not locate compiled kernels under artifacts/kernels/<arch>-<isa>/; "
        "run `python3 scripts/build.py` first."
    )


def f32_round(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def test_example_cpu_cabi(kernels_dir: Path | None = None) -> None:
    """Pure-CPU L0 test of `example_cpu.so` through 112-byte `KernCpuCtx`."""
    assert ctypes.sizeof(KernCpuCtx) == 112
    assert KernCpuCtx.worker_numa_node.offset == 96
    assert KernCpuCtx.parallel_for_numa.offset == 104

    kdir = discover_kernels_dir(kernels_dir, cpu_only=True)
    so_path = kdir / "example_cpu.so"
    assert so_path.is_file(), f"missing {so_path}"

    num_layers = 2
    rows = 3
    dim = 128
    layer = 1
    total = rows * dim

    ram_w = (ctypes.c_float * (num_layers * dim))()
    for l_idx in range(num_layers):
        for c in range(dim):
            ram_w[l_idx * dim + c] = f32_round((l_idx + 1) * 0.5 + (c % 7) * 0.125)

    io_x = (ctypes.c_float * total)()
    for i in range(total):
        io_x[i] = f32_round(0.05 * ((i % 29) - 14))
    io_y = (ctypes.c_float * total)()

    watch_value = ((layer + 1) << 48) | ((rows & 0xFFFF) << 32) | dim
    args_pack = struct.pack(
        "<QQQQII",
        ctypes.addressof(ram_w),
        ctypes.addressof(io_x),
        ctypes.addressof(io_y),
        watch_value,
        16384,
        0,
    )
    assert len(args_pack) == 40

    with CpuAbiRunner(so_path, num_workers=4, num_numa_nodes=2) as runner:
        abi_args_size = runner.get_op_abi_args_size("kern_cpu_example_op")
        assert abi_args_size == len(args_pack), (
            f"kern_cpu_example_op__abi_args_size returned {abi_args_size}, expected {len(args_pack)}"
        )

        ctx = runner.make_ctx(watch_value=watch_value, step_id=7)
        assert ctx.struct_size == 112
        assert ctx.worker_numa_node(ctx.pool_handle, 0) == 0
        assert ctx.worker_numa_node(ctx.pool_handle, 1) == 1

        seen_chunks: list[tuple[int, int]] = []

        def _numa_task(wid: int, cid: int, _uctx: Any) -> None:
            seen_chunks.append((int(wid), int(cid)))

        cb = TASK_FN_TYPE(_numa_task)
        ctx.parallel_for_numa(ctx.pool_handle, 1, 6, cb, None)
        assert sorted(cid for _, cid in seen_chunks) == list(range(6))
        assert all((wid % 2) == 1 for wid, _ in seen_chunks)

        rc = runner.call_op("kern_cpu_example_op", args_pack, ctx)
        assert rc == 0, f"kern_cpu_example_op returned error {rc}"

        bias = f32_round((layer + 1) * 0.25)
        max_err = 0.0
        for idx in range(total):
            col = idx % dim
            expected = f32_round(f32_round(io_x[idx] * ram_w[layer * dim + col]) + bias)
            err = abs(io_y[idx] - expected)
            max_err = max(max_err, err)
        assert max_err < 1e-5, f"CPU output mismatch: max_err={max_err}"

        # Fail-closed ABI & argument checks
        bad_abi_ctx = runner.make_ctx(watch_value=watch_value, abi_version=99)
        assert runner.call_op("kern_cpu_example_op", args_pack, bad_abi_ctx) == -2
        small_struct_ctx = runner.make_ctx(watch_value=watch_value, struct_size=96)
        assert runner.call_op("kern_cpu_example_op", args_pack, small_struct_ctx) == -2
        bad_watch_ctx = runner.make_ctx(watch_value=watch_value ^ 1)
        assert runner.call_op("kern_cpu_example_op", args_pack, bad_watch_ctx) != 0
        assert runner.call_op("kern_cpu_example_op", args_pack, ctx, args_size=8) != 0


def test_example_gpu_cubin(kernels_dir: Path | None = None, gpu: int = 0) -> None:
    """GPU L0 test of `example_gpu.cubin` via pure-Python `ctypes` `CudaDriver`."""
    kdir = discover_kernels_dir(kernels_dir, gpu_only=True)
    cubin_path = kdir / "example_gpu.cubin"
    assert cubin_path.is_file(), f"missing {cubin_path}"

    num_layers = 2
    rows = 4
    dim = 128
    max_ctx = 2048
    total = rows * dim
    grid_x = (total + 255) // 256

    tokens = [10, 11, 12, 13]
    positions = [0, 1, 2, 3]
    cap_val = 64 * 1024 * 1024

    with CudaDriver(gpu=gpu) as cu:
        cu.load_cubin("example_gpu", cubin_path)

        d_ram_w = cu.alloc(num_layers * dim * 4)
        d_tok = cu.alloc(rows * 8)
        d_pos = cu.alloc(rows * 4)
        d_cap = cu.alloc(8)
        d_cache = cu.alloc(64)
        d_x = cu.alloc(total * 4)
        d_gpu = cu.alloc(total * 4)
        d_mb_io_x = cu.alloc(total * 4)
        d_mb_done = cu.alloc(8)
        d_mb_ready = cu.alloc(8)
        d_cpu = cu.alloc(total * 4)
        d_shared = cu.alloc(total * 4)
        d_combined = cu.alloc(total * 4)
        d_out = cu.alloc(total * 4)

        cu.copy_htod(d_tok, struct.pack(f"<{rows}q", *tokens))
        cu.copy_htod(d_pos, struct.pack(f"<{rows}i", *positions))
        cu.copy_htod(d_cap, struct.pack("<Q", cap_val))
        # Pre-set mb_done=1 to verify publish_layer resets it to 0 before setting mb_ready.
        cu.copy_htod(d_mb_done, struct.pack("<Q", 1))
        cu.copy_htod(d_mb_ready, struct.pack("<Q", 0))

        # 1. init_ram_weights
        cu.launch(
            "example_gpu",
            "init_ram_weights",
            ((num_layers * dim + 255) // 256, 1, 1),
            (256, 1, 1),
            [ctypes.c_uint64(d_ram_w), ctypes.c_uint32(num_layers), ctypes.c_uint32(dim)],
        )
        # 2. embed_step (packed 56B EmbedArgs: num_seqs=1)
        embed_pack = struct.pack(
            "<QQQQQIIII", d_tok, d_pos, d_cap, d_cache, d_x, rows, dim, max_ctx, 1
        )
        embed_arg = (ctypes.c_ubyte * len(embed_pack)).from_buffer_copy(embed_pack)
        cu.launch("example_gpu", "embed_step", (grid_x, 1, 1), (256, 1, 1), [embed_arg])

        # 3. publish_layer (packed 56B PublishArgs: exercises __syncthreads, __threadfence_system, doorbell)
        layer = 0
        publish_pack = struct.pack(
            "<QQQQQIIII",
            d_x,
            d_gpu,
            d_mb_io_x,
            d_mb_done,
            d_mb_ready,
            layer,
            rows,
            dim,
            16384,
        )
        publish_arg = (ctypes.c_ubyte * len(publish_pack)).from_buffer_copy(publish_pack)
        cu.launch("example_gpu", "publish_layer", (1, 1, 1), (256, 1, 1), [publish_arg])

        # 4. shared_branch -> combine_layer -> copy_output
        cu.launch(
            "example_gpu",
            "shared_branch",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_x),
                ctypes.c_uint64(d_shared),
                ctypes.c_uint32(layer),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.launch(
            "example_gpu",
            "combine_layer",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_gpu),
                ctypes.c_uint64(d_cpu),
                ctypes.c_uint64(d_shared),
                ctypes.c_uint64(d_combined),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.launch(
            "example_gpu",
            "copy_output",
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(d_combined),
                ctypes.c_uint64(d_out),
                ctypes.c_uint32(rows),
                ctypes.c_uint32(dim),
            ],
        )
        cu.synchronize()

        got_cache = struct.unpack("<Q", cu.copy_dtoh(d_cache, 8))[0]
        assert got_cache == cap_val, f"expert_cache[0] = {got_cache}, expected {cap_val}"

        got_mb_done = struct.unpack("<Q", cu.copy_dtoh(d_mb_done, 8))[0]
        got_mb_ready = struct.unpack("<Q", cu.copy_dtoh(d_mb_ready, 8))[0]
        exp_doorbell = ((layer + 1) << 48) | ((rows & 0xFFFF) << 32) | dim
        assert got_mb_done == 0, f"publish_layer mb_done = {got_mb_done}, expected 0"
        assert got_mb_ready == exp_doorbell, f"publish_layer mb_ready = {got_mb_ready:#x}, expected {exp_doorbell:#x}"

        got_w = struct.unpack(f"<{num_layers * dim}f", cu.copy_dtoh(d_ram_w, num_layers * dim * 4))
        got_mb_x = struct.unpack(f"<{total}f", cu.copy_dtoh(d_mb_io_x, total * 4))
        got_out = struct.unpack(f"<{total}f", cu.copy_dtoh(d_out, total * 4))

        for l_idx in range(num_layers):
            for c in range(dim):
                exp_w = (l_idx + 1) * 0.5 + (c % 7) * 0.125
                assert abs(got_w[l_idx * dim + c] - exp_w) < 1e-5

        gpu_scale = 1.0 + 0.25 * (layer + 1)
        max_mb_err = 0.0
        max_err = 0.0
        for r in range(rows):
            for c in range(dim):
                x_val = (tokens[r] + positions[r]) * 0.01 + c * 0.001 + max_ctx * 0.0001
                gpu_val = x_val * gpu_scale
                shared_val = x_val * 0.5 + (layer + 1)
                exp = gpu_val + 0.0 + shared_val
                idx = r * dim + c
                max_mb_err = max(max_mb_err, abs(got_mb_x[idx] - x_val))
                max_err = max(max_err, abs(got_out[idx] - exp))
        assert max_mb_err < 1e-5, f"publish_layer mb_io_x mismatch: max_err={max_mb_err}"
        assert max_err < 1e-4, f"GPU output mismatch: max_err={max_err}"

        # 5. publish_layer empty-work bypass path (`rows == 0` -> sets mb_done=1 without ringing mb_ready)
        cu.copy_htod(d_mb_done, struct.pack("<Q", 0))
        cu.copy_htod(d_mb_ready, struct.pack("<Q", 0))
        bypass_pack = struct.pack(
            "<QQQQQIIII", d_x, d_gpu, d_mb_io_x, d_mb_done, d_mb_ready, layer, 0, dim, 16384
        )
        bypass_arg = (ctypes.c_ubyte * len(bypass_pack)).from_buffer_copy(bypass_pack)
        cu.launch("example_gpu", "publish_layer", (1, 1, 1), (256, 1, 1), [bypass_arg])
        cu.synchronize()
        assert struct.unpack("<Q", cu.copy_dtoh(d_mb_done, 8))[0] == 1
        assert struct.unpack("<Q", cu.copy_dtoh(d_mb_ready, 8))[0] == 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Run L0 CPU + GPU operator unit tests.")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument("--cpu-only", action="store_true", help="Run only pure-CPU C-ABI unit test")
    mode_group.add_argument("--gpu-only", action="store_true", help="Run only GPU .cubin unit test")
    ap.add_argument(
        "--sanitize",
        action="store_true",
        help="Re-run GPU test under compute-sanitizer (memcheck, synccheck, racecheck)",
    )
    args = ap.parse_args()

    kernels_dir = args.kernels.resolve() if args.kernels is not None else None
    if not args.gpu_only:
        test_example_cpu_cabi(kernels_dir)
        print("L0 CPU C-ABI (112B KernCpuCtx) test: PASS")

    if not args.cpu_only:
        if args.sanitize:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--gpu-only", "--gpu", str(args.gpu)]
            if kernels_dir is not None:
                cmd.extend(["--kernels", str(kernels_dir)])
            for tool in ("memcheck", "synccheck", "racecheck"):
                run_compute_sanitizer(cmd, tool=tool, cwd=ROOT)
            print("L0 GPU .cubin + compute-sanitizer (memcheck, synccheck, racecheck) test: PASS")
        else:
            test_example_gpu_cubin(kernels_dir, gpu=args.gpu)
            print("L0 GPU .cubin test: PASS")


if __name__ == "__main__":
    main()
