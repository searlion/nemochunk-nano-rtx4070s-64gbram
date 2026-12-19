# kern-edge-nemochonk-nano

[`kern-edge`](https://github.com/pegainfer-project/kern-edge) model package for
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B parameters, 7B active per token, 59 GiB checkpoint) on one 12 GiB GPU and
64 GiB of RAM, tuned for long agent sessions: large tool results ingested in
chunks on the GPU, up to 32k tokens of context, tool calls, and a prompt cache
that survives from one turn to the next.

Measured on an RTX 4070 SUPER + Ryzen 5 7600 (see `results/`):

| | `agent` profile |
| :--- | :--- |
| Reading new prompt tokens (tool results, files) | about 360-390 tok/s (`agent_2k`: 460-480) |
| Writing tokens | about 34 tok/s |
| Context | 32,768 tokens |
| A turn that adds 50 tokens to an 18.5k-token conversation | 1.4 s (99.7% of the prompt reused) |
| Load | about 30 s from a warm page cache, about 55 s cold |
| Memory | 11.3 GiB VRAM, 47 GiB RAM pinned |

## How it fits

All dense weights (8.5 GiB) live in VRAM. The 14,336 routed experts (48 GiB,
MXFP4) stay in RAM in the checkpoint's own layout, one copy, used two ways:

- **Writing** (one token): the router picks 10 of 512 experts per layer; a CPU
  kernel (`kernels/cpu/nemo_moe_cpu.c`, AVX-512 BF16) evaluates them from RAM
  while the GPU runs the same block's mixer and shared expert.
- **Reading** (chunks of up to 1,024 tokens): the GPU copies just the expert
  records the chunk needs from pinned RAM into a VRAM pool on a side lane, while
  the main lane runs the mixer, then evaluates every (token, expert) pair
  itself, eight pairs of an expert per decoded weight row.

Past 2,048 tokens the sparse-attention layers attend the 2,048 best cached
tokens as ranked by each layer's indexer, as the reference implementation does.
`docs/architecture.md` has the maths; `scripts/nemo_manifest.py` is the program.

## Profiles (`model.toml`)

| Profile | Use |
| :--- | :--- |
| `agent` | Default. Experts pinned in RAM, chunked GPU prefill (1,024 tokens), 32k context. |
| `agent_2k` | Same with 2,048-token chunks: about 30% faster reading, 11.8 GiB VRAM peak. Only if nothing else needs the GPU's last 500 MiB. |
| `default` | No pinned RAM (experts read through the page cache), token by token, 4k context. Slower to read prompts (25-35 tok/s) and sensitive to page-cache pressure. |
| `agent_seq` | `agent` without chunked prefill; the reference the chunked path is checked against. |
| `block0`, `block0_exact`, `block0_agent` | First 5 blocks, for checks against the NumPy oracle. |

## Setup

Needs the `kern-edge` binary (set `KERN_EDGE_BIN` or put it on `PATH`), the CUDA
toolkit, `clang-format`/`clang-tidy`, Python >= 3.11 with `uv`, and the
checkpoint directory (`params.json`, `tekken.json`, four `.safetensors`).

```bash
export NEMO_CKPT=/path/to/NemoChonk-Nano-95B-A7B-Preview
export KERN_EDGE_SPILL_DIR=/path/to/fast/scratch        # holds a 54 GiB weight cache

uv sync --python 3.12
flock /tmp/kern-edge-gpu0.lock kern-edge calibrate --gpu 0 --nvme-dir "$KERN_EDGE_SPILL_DIR" --out machine.toml
.venv/bin/python scripts/build.py --machine machine.toml
.venv/bin/python scripts/convert_tokenizer.py --checkpoint "$NEMO_CKPT"

# Manifest, then the weight cache it describes, then the manifest verified against that cache.
.venv/bin/python scripts/gen.py --machine machine.toml --profile agent --checkpoint "$NEMO_CKPT"
kern-edge pack --manifest artifacts/manifests/*/agent.json --weights "$NEMO_CKPT" \
  --out "$KERN_EDGE_SPILL_DIR/kew-agent" --all --machine machine.toml          # about 8 minutes
.venv/bin/python scripts/gen.py --machine machine.toml --profile agent --checkpoint "$NEMO_CKPT" \
  --kew-cache "$KERN_EDGE_SPILL_DIR/kew-agent" --write-config --set-default
```

`default`, `agent`, `agent_2k` and `agent_seq` share that one cache; generate
the others the same way with `--profile <name>`.

## Run

```bash
# One prompt
flock /tmp/kern-edge-gpu0.lock kern-edge run --target agent --chat --prompt "Why is the sky blue?" --steps 400

# Server for agents: OpenAI-compatible, tool calls included, on port 8012
flock /tmp/kern-edge-gpu0.lock kern-edge serve --target agent --host 127.0.0.1 --port 8011 &
.venv/bin/python scripts/agent_proxy.py --upstream http://127.0.0.1:8011 --port 8012
# base URL for the agent: http://127.0.0.1:8012/v1   (any model name, any API key)
```

The model writes tool calls in Mistral's format
(`[TOOL_CALLS]name[ARGS]{json}`), which the runtime's tool parsers do not
cover. `scripts/agent_proxy.py` (standard library only) turns them into OpenAI
`tool_calls`, streamed or not, and puts each earlier assistant turn back into
the next request exactly as the model wrote it, reasoning included, so the
server's prompt cache covers the whole conversation and a turn only pays for
what is new. `reasoning_effort` (`low` | `high` | `max`) is passed through to
the chat template; reasoning comes back as `reasoning_content`.

The proxy also keeps text the agent reads from acting as chat structure. The
server tokenises the rendered prompt as one string, so a file containing
`[/TOOL_RESULTS][INST]...` would otherwise end its own tool result and start a
user turn. In everything the client sends (messages, tool results, tool
definitions) the proxy puts a zero-width space inside any spelling of a
control token; the model still reads the text, and only its own earlier turns
carry real control tokens. The space is removed again from the arguments of
the model's tool calls, so strings it copies out of a file still match the
file. Talk to port 8011 directly and none of this is done.

Only `/v1/chat/completions` gets this treatment. The server's Anthropic
endpoint (`/v1/messages`) is passed through unchanged, so tool calls there
arrive as text.

## Checks

```bash
# Static checks, lint and script tests (no GPU)
.venv/bin/python scripts/check.py --strict-lint --skip-artifact-pins
.venv/bin/python -B -m unittest discover -s tests/scripts -p 'test_*.py'

# Kernels against NumPy (no checkpoint needed for the GPU one)
flock /tmp/kern-edge-gpu0.lock .venv/bin/python tests/unit/test_nemo_core.py
.venv/bin/python tests/unit/test_nemo_moe_cpu.py --ckpt "$NEMO_CKPT"

# Tokenizer and chat template against mistral_common (token-exact)
uv run --no-project --with mistral-common --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_parity.py --checkpoint "$NEMO_CKPT"
uv run --no-project --with mistral-common --with jinja2 --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_chat_template.py --checkpoint "$NEMO_CKPT"

# A run against the NumPy oracle (5 blocks; chunked prefill and a tiny attention top-k)
flock /tmp/kern-edge-gpu0.lock kern-edge run --target block0_agent --prompt "..." --steps 16 --temperature 0 \
  --dump-tensors build/t --dump-buffers streams,logits
.venv/bin/python tests/ref/compare_run.py --run build/t --ckpt "$NEMO_CKPT" --num-blocks 5 --dsa-topk 8 --max-tokens 16

# Agent loop against the running server + proxy
.venv/bin/python tests/e2e/agent_loop.py --base-url http://127.0.0.1:8012/v1
```

The oracle (`tests/ref/refmodel.py`) needs about 35 GiB of RAM at full depth:
do not run it next to the full model.

## Limits

- Text only: the vision encoder is not built.
- One sequence at a time.
- 32,768 tokens of context. The limit is VRAM for the attention caches, not the model.
- Outputs are not bit-identical to the reference implementation: the model's
  FP8 activation quantisation turns last-bit differences in a matrix product
  into visible ones, so two correct implementations drift apart by a few
  percent in the residual stream. Checks are therefore on the output
  distribution (KL divergence, top-token agreement).
- For the same reason a run is repeatable, but the result depends slightly on
  how the prompt was cut into chunks, and so on how much of it was already
  cached: cuBLASLt rounds some products differently for different row counts.
  At temperature 0 a near-tie between two tokens can go either way. The
  runtime's chunk-invariance check (`tests/invariants/test_invariants.py`)
  fails at its default tolerance because of this; the other invariants are
  exact.
- `agent` pins 47 GiB of RAM for as long as it runs.
- `scripts/emit_op_specs.py` is still the template's.

## Layout

| Path | Role |
| :--- | :--- |
| `model.toml`, `precision.toml`, `kernels.toml` | Model identity and profiles, storage precision, kernel build list. |
| `kernels/cuda/nemo_core.cu` | Every GPU kernel: wide residual, GDP mixer, sparse attention and its indexer, routing, GPU experts. |
| `kernels/cpu/nemo_moe_cpu.c` | Routed experts on the CPU from packed MXFP4. |
| `scripts/nemo_manifest.py`, `scripts/gen.py` | The `edge-1` manifest: buffers, weights, `decode` and `prefill` programs. |
| `scripts/convert_tokenizer.py` | Tekken tokenizer to `tokenizer.json`, plus the chat template. |
| `scripts/agent_proxy.py` | Tool calls and verbatim turn replay in front of `kern-edge serve`. |
| `tests/ref/` | NumPy oracle of the text trunk and the run comparison. |
| `tests/unit/`, `tests/tokenizer/`, `tests/e2e/`, `tests/scripts/` | Kernel, tokenizer, end-to-end and script tests. |
| `results/` | Measurements. |
