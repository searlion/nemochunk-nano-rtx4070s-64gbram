# kern-edge-template

Model-agnostic, hardware-agnostic GitHub template repository for
[`kern-edge`](https://github.com/pegainfer-project/kern-edge) model packages
(`VRAM <-> DRAM <-> NVMe`, single-machine edge inference).

A freshly instantiated repository builds a working dual-engine starter skeleton
(reproducible CUDA `.cubin` + 112-byte `KernCpuCtx` `cpu_cabi` `.so`), emits a
verified `edge-1` manifest, and runs end-to-end on any supported GPU + CPU host
with zero external model weights.

---

## Ecosystem

- **Runtime**: [`pegainfer-project/kern-edge`](https://github.com/pegainfer-project/kern-edge) — zero-tax, model-agnostic inference engine (`calibrate`, `pack`, `verify`, `dump`, `test`, `bench`, `run`, `serve`).
- **Model package (this template)**: model-specific `edge-1` manifests, reproducible GPU/CPU kernels, monotonic workloads, and L0–L2 verification suites.
- **Agent skills**: [`pegainfer-project/kern-edge-skills`](https://github.com/pegainfer-project/kern-edge-skills) — `kern-edge-bringup`, `system-roofline`, and `kern-edge-optimize` for autonomous bring-up and Two-Tier optimization.

---

## Prerequisites

- **`kern-edge` binary & CPU ABI header**: build or install
  [`kern-edge`](https://github.com/pegainfer-project/kern-edge) so `kern-edge`
  is on `PATH` and `<kern_edge_cpu_abi.h>` is discoverable (either as a sibling
  directory `../kern-edge/include` or via `KERN_EDGE_BIN` and
  `KERN_EDGE_INCLUDE`).
- **Python `>= 3.11` + `uv`**: scripts under `scripts/` are pure Python stdlib
  (`tomllib`); `.venv/` installs only the lean dependency set in `pyproject.toml`
  (`numpy`, `ml-dtypes`, `safetensors`, `pyarrow`, `pytest`, `jsonschema`,
  `pyyaml`) — zero PyTorch and zero `transformers`.
- **Toolchains**: `gcc` or `clang`, `clang-format`, `clang-tidy`, and NVIDIA
  CUDA Toolkit (`nvcc` — optional if you only run pure-CPU checks).

---

## Fastest Way: Bring Up & Optimize a New Model with Agents

1. **Instantiate a new model repository from this template**:
   ```bash
   # Option A — GitHub template (single clean root commit + remote repo):
   gh repo create <owner>/kern-edge-<model> \
     --template pegainfer-project/kern-edge-template --clone
   cd kern-edge-<model>

   # Option B — Pure local init (no remote yet, zero untracked copy leakage):
   mkdir -p kern-edge-<model>
   git -C /path/to/kern-edge-template archive HEAD | tar -x -C kern-edge-<model>
   cd kern-edge-<model> && git init && git add -A
   git commit -m "chore: initialize kern-edge-<model> from kern-edge-template"
   ```
   *(Or click **Use this template** on GitHub and `git clone`.)*

2. **Bootstrap `.venv` once** *(optional — `kern-edge-bringup` runs this automatically in Phase 0 if `.venv` is absent)*:
   ```bash
   uv sync --python 3.12
   ```
   *(Optional extra: `uv pip install 'lm-eval>=0.4'` only if you later run
   non-GSM8K benchmarks via `tests/e2e/run_eval.py --mode server --lm-eval`.)*

3. **Install [`kern-edge-skills`](https://github.com/pegainfer-project/kern-edge-skills)**
   into your agent harness (`~/.claude/skills`, `~/.agents/skills`, or
   `~/.gemini/config/skills`).

4. **Drive bring-up, then optimization inside `kern-edge-<model>`**:
   - **Bring-up (`kern-edge-bringup`)**: you do **not** need to hand-edit
     `machine.toml`, `model.toml`, `precision.toml`, `kernels.toml`, or
     `workloads/`. Point the agent to your local Hugging Face checkpoint
     directory, architecture reference, and target GPU/RAM budget; it
     calibrates `machine.toml`, probes `.safetensors`, rewrites all starter
     specs/workloads/kernels/README, verifies through L0–L1 + Three-Layer
     Verification, freezes the SHA-256 logits anchor, and writes a 4-engine
     baseline roofline.
   - **Optimize (`system-roofline` + `kern-edge-optimize`)**: start an
     interactive or overnight Two-Tier optimization campaign (Tier A macro
     offload/precision topology first, then Tier B micro GPU/CPU kernels) gated
     strictly by `check.py`, `test invariants`/`test span`, frozen logits, and
     ABBA `kern-edge bench --compare`.

---

## Quickstart: Verify the Starter Skeleton Locally

### Pure-CPU 30-Second Check (No GPU Required)

```bash
uv sync --python 3.12
.venv/bin/python scripts/check.py --strict-lint
.venv/bin/python -B -m unittest discover -s tests/scripts -p 'test_*.py'
.venv/bin/python scripts/build.py --only example_cpu
.venv/bin/python tests/unit/test_example_ops.py --cpu-only
```

### Full Dual-Engine GPU + CPU Smoke Test

```bash
export KERN_EDGE_SPILL_DIR=/path/to/nvme/kern-edge-spill

# 1. Calibrate local machine once (optional; auto-detected if omitted)
flock /tmp/kern-edge-gpu0.lock kern-edge calibrate \
  --gpu 0 --nvme-dir "$KERN_EDGE_SPILL_DIR" --out machine.toml

# 2. Compile starter GPU (.cubin) + CPU (cpu_cabi .so) kernels
.venv/bin/python scripts/build.py --machine machine.toml

# 3. Generate verified edge-1 manifest and local kern-edge.toml
.venv/bin/python scripts/gen.py --machine machine.toml \
  --nvme-dir "$KERN_EDGE_SPILL_DIR" --write-config --set-default

# 4. Run pure-CPU static, lint, and script unit tests
.venv/bin/python scripts/check.py --strict-lint --machine machine.toml
.venv/bin/python -B -m unittest discover -s tests/scripts -p 'test_*.py'

# 5. Run L0 unit tests (112B KernCpuCtx CPU + GPU .cubin) and L1 runtime invariants
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_example_ops.py
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/invariants/test_invariants.py

# 6. Run single-graph replay and starter workload benchmark
flock /tmp/kern-edge-gpu0.lock kern-edge run --program decode --steps 5 --dump-tensors build/smoke_out
flock /tmp/kern-edge-gpu0.lock kern-edge bench --workload workloads/serve.toml
```

---

## Repository Layout & Command Cheat Sheet

| Path / Script | Role |
| :--- | :--- |
| `model.toml` | Model identity, shared `[geometry]`, supported GPU/CPU `[targets]` (incl. `sm_121`), and thin `[profiles.*]` deltas (`default`, `block0`, `uva`, `dma`, `spec_decode`). |
| `precision.toml` | 8-section model-agnostic storage, startup-derived quantization, KV/aux cache, recurrent-state, and compute policy using strict `edge-1` `DType` tokens. |
| `kernels.toml` | Dual-target AOT build manifest (`[cuda_kernels.*]`, `[cpu_kernels.*]`), per-ISA flags, forbidden SASS/ISA guards, and SHA-256 artifact pins. |
| `kernels/cuda/`, `kernels/cpu/` | CUDA `.cu` sources (reproducible `.cubin`) and C11/C++17 `cpu_cabi` `.so` sources (`112B` `KernCpuCtx` + optional `<entry>__abi_args_size`). |
| `workloads/{serve,guard}.toml` | Monotonically ordered (`context * seqs`) `kern-edge bench` scenarios (`serve.toml` optimization objective + non-speculative `guard.toml` regression guard). |
| `scripts/build.py` | Reproducible dual-target compiler (`--only`, `--pin`, `--verify-sha`, `--machine`). |
| `scripts/gen.py` | Emits verified `edge-1` manifests, `kern-edge.toml` (`--write-config --set-default`), and `10.0`-normalized workloads (`--write-workloads`). |
| `scripts/check.py` | Pure-CPU static validator (`--strict-lint`, `--skip-artifact-pins`, `--repo-root`): TOML/workload/precision checks, AST syntax, `clang-format`, `clang-tidy`, and `kern-edge verify`. |
| `scripts/pack.py` | Packs 4096B-aligned `.kew` caches (`--only-tier nvme_direct` or `--all --run-derive`). |
| `scripts/emit_op_specs.py` | Emits 4-engine analytical `op_specs.json` for `system-roofline`. |
| `tests/{scripts,unit,invariants,e2e}/` | Pure-CPU script tests, L0 pure-NumPy/112B C-ABI/CUDA tests, L1 runtime invariants, and L2 `run_eval.py` (GSM8K/MCQ/exact + `mean_accept_len`/`effective_tok_s`). |
| `kern-edge.toml.example`, `results/` | Local workspace config template and compact benchmark/eval summaries. |

---

## Manual Customization Workflow

1. **Lock model config & workloads**: update `[model]`/`[geometry]` in `model.toml`, `precision.toml`, and `kernels.toml`, then generate monotonic `10.0`-normalized workloads via `.venv/bin/python scripts/gen.py --write-workloads --machine machine.toml`.
2. **Build & verify dual-target kernels (L0)**: implement GPU `.cu` and CPU `.c`/`.cpp` ops under `kernels/`, verifying each op in `tests/unit/` against pure FP32/FP64 NumPy math (plus `compute-sanitizer` `memcheck`/`synccheck`/`racecheck` on GPU).
3. **Wire `edge-1` manifests (`block0` -> full layers)**: replace the starter graph in `scripts/gen.py` with your model's profiles (4-layer `block0` bring-up slice first, then full-layer `default`/`uva`/`dma`/`spec_decode`), debugging mismatches with `kern-edge dump --after <label>:<buf> --out <dir>`.
4. **Pass the Three-Layer Verification Loop**:
   - **Static & L1**: `.venv/bin/python scripts/check.py --strict-lint --machine machine.toml` and `tests/invariants/test_invariants.py`.
   - **Layer 1 (Offline Bench & Roofline)**: `kern-edge bench` on both `workloads/serve.toml` and `workloads/guard.toml` (omit `--kv-resident` so elastic VMM runs automatically) + `scripts/emit_op_specs.py`.
   - **Layer 2 (E2E Accuracy & Spec Acceptance)**: `tests/e2e/run_eval.py --mode batch --dataset <dir_or_file> --chat --resume` (`--limit 200` for iteration, `--limit 0` for full acceptance against published reference scores; natively reads `.parquet`, `.jsonl`, or HF dataset dirs excluding `train*` splits).
   - **Layer 3 (Live Serving)**: smoke-test `kern-edge serve` (streaming usage, `cached_tokens`, `max_context`, concurrency, and cold-tier prefix reuse).
5. **Anchor & Optimize**: freeze the SHA-256 logits baseline (`kern-edge test logits record`), then run Tier A (macro offload/precision topology) and Tier B (micro GPU/CPU kernel) iterations gated by `kern-edge test span`, `kern-edge test logits check`, and `kern-edge bench --compare <cand> --abba-rounds 2`.
