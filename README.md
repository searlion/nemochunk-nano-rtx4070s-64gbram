# NemoChonk-Nano on an RTX 4070 SUPER and 64 GB of RAM

Run [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B parameters, 7B active per token, 59 GiB checkpoint) on one 12 GiB GPU as
a local backend for coding agents: an OpenAI-compatible server with tool
calls, up to the model's full 262,144 tokens of context, and a prompt cache that carries over from
one turn to the next.

This repository is a model package for the
[`kern-edge`](https://github.com/pegainfer-project/kern-edge) runtime: the
kernels, the execution plan and the serving glue. It contains no weights. You
download those from Mistral's Hugging Face repository and this package builds
its own cache from them (about 8 minutes, once).

Measured on an RTX 4070 SUPER + Ryzen 5 7600 + 64 GB DDR5
([latest measurements](results/2026-12-21-speculation-and-tensor-cores.md); write-ups of the
[speed-up](docs/speedup.md), [what was changed](docs/optimizations.md),
[the quality checks](docs/quality.md) and
[a comparison with nemochonk-engine](docs/comparison.md)):

| | `agent` (exact weights) | `agent_q8` (8-bit dense weights) | `agent_q8_128k` |
| :--- | :--- | :--- | :--- |
| Reading new prompt tokens (files, tool results) | 499 tokens/s | 1,829 tokens/s | 1,828 tokens/s |
| Writing tokens, greedy (speculative) | 39 tokens/s (no speculation) | 64-69 tokens/s | 60-68 tokens/s |
| Writing tokens, sampled (no speculation) | 39 tokens/s | 56 tokens/s | 56 tokens/s |
| Context | 32,768 tokens | 32,768 tokens | 131,072 tokens |
| Question about a 25,713-token log | | 15.0 s | 15.1 s |
| Question about a 100,071-token log | | | 50.0 s |
| Five-turn agent task with tool calls, 19k tokens | | 18.7 s | 18.8 s |
| Load | about 30 s warm, about 55 s cold | about 30 s warm | about 30 s warm |
| Memory while running | 11.6 GiB VRAM, 47 GiB RAM (pinned) | 11.3 GiB VRAM, 47 GiB RAM (pinned) | 11.2 GiB VRAM, 47 GiB RAM (pinned) |

`agent` serves the checkpoint's weights as they are. The `agent_q8` profiles
round the dense matrices the reference keeps in BF16 to 8-bit integers (0.83%
relative error; the FP8 ones are stored exactly) and use the VRAM that frees for
a larger expert cache and 4,096-token chunks. `agent_q8_128k` trades 226 cached
experts for four times the context and writes about 2% slower;
`agent_q8_256k` (262,144 tokens, 1,024 cached experts) answered a question about
a 251,486-token log in 139 s and writes at 63-67 tokens/s.

## What you need

| | |
| :--- | :--- |
| GPU | NVIDIA, 12 GiB. Built and tested on an RTX 4070 SUPER only. |
| CPU | x86-64 with AVX-512 BF16: AMD Zen 4 or later, Intel Sapphire Rapids or later. Check with `grep -c avx512_bf16 /proc/cpuinfo`. |
| RAM | 64 GB. The default profile pins 47 GiB. |
| Disk | About 115 GiB on an SSD: 59 for the checkpoint, 54 for the cache. The `agent_q8` profiles need 80 GiB more. |
| OS | Linux with a recent NVIDIA driver. |
| Tools | CUDA toolkit (`nvcc`; tested with 13.0), Rust 1.85 or later, [`uv`](https://docs.astral.sh/uv/), the Hugging Face CLI (`hf`). |

Close other programs that use the GPU: the model needs all but about 700 MiB
of a 12 GiB card.

## Install

```bash
# 1. The runtime and this package, side by side
git clone https://github.com/pegainfer-project/kern-edge
git clone https://github.com/searlion/nemochunk-nano-rtx4070s-64gbram
(cd kern-edge && cargo build --release)
export KERN_EDGE_BIN=$PWD/kern-edge/target/release/kern-edge
export PATH=$PWD/kern-edge/target/release:$PATH

# 2. The weights (59 GiB), from Mistral
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 --local-dir "$PWD/NemoChonk-Nano"
export NEMO_CKPT=$PWD/NemoChonk-Nano

# 3. Build the package
cd nemochunk-nano-rtx4070s-64gbram
export KERN_EDGE_SPILL_DIR=$PWD/.kern-edge/spill     # any SSD directory with 54 GiB free
mkdir -p "$KERN_EDGE_SPILL_DIR"
uv sync --python 3.12
export PATH=$PWD/.venv/bin:$PATH

kern-edge calibrate --gpu 0 --nvme-dir "$KERN_EDGE_SPILL_DIR" --out machine.toml
python scripts/build.py --machine machine.toml               # compiles the GPU and CPU kernels
python scripts/convert_tokenizer.py --checkpoint "$NEMO_CKPT"

# 4. Execution plan, then the weight cache it describes, then the plan checked against the cache
python scripts/gen.py --machine machine.toml --profile agent --checkpoint "$NEMO_CKPT"
kern-edge pack --manifest artifacts/manifests/*/agent.json --weights "$NEMO_CKPT" \
  --out "$KERN_EDGE_SPILL_DIR/kew-agent" --all --machine machine.toml
python scripts/gen.py --machine machine.toml --profile agent --checkpoint "$NEMO_CKPT" \
  --kew-cache "$KERN_EDGE_SPILL_DIR/kew-agent" --write-config --set-default
```

The last command should print a line starting with `Verified:`. It writes
`kern-edge.toml`, which is what `--target agent` below refers to.

Optional, for the faster `agent_q8` profiles (28 GiB of rewritten weights and a
second 52 GiB cache on disk, about 11 minutes; both profiles use the same cache):

```bash
python scripts/gen.py --machine machine.toml --profile agent_q8 --checkpoint "$NEMO_CKPT" --no-verify
python scripts/quantise_dense.py --manifest artifacts/manifests/*/agent_q8.json \
  --checkpoint "$NEMO_CKPT" --out "$KERN_EDGE_SPILL_DIR/ckpt-q8"
python scripts/gen.py --machine machine.toml --profile agent_q8 --checkpoint "$KERN_EDGE_SPILL_DIR/ckpt-q8" --no-verify
kern-edge pack --manifest artifacts/manifests/*/agent_q8.json --weights "$KERN_EDGE_SPILL_DIR/ckpt-q8" \
  --out "$KERN_EDGE_SPILL_DIR/kew-agent-q8" --all --machine machine.toml
python scripts/gen.py --machine machine.toml --profile agent_q8 --checkpoint "$KERN_EDGE_SPILL_DIR/ckpt-q8" \
  --kew-cache "$KERN_EDGE_SPILL_DIR/kew-agent-q8" --write-config
```

`quantise_dense.py` prints how many values it stored exactly and the rounding
error of the rest. Then use `--target agent_q8` wherever the text below says
`--target agent`. For 128k or 256k tokens of context, generate `agent_q8_128k` or
`agent_q8_256k` the same way with the same two directories (the last command
only) and use that target.

Keep the checkpoint directory: the runtime checks the cache against it at every
start.

## Use

Try one prompt:

```bash
kern-edge run --target agent --chat --prompt "Why is the sky blue?" --steps 300
```

Serve it. Two processes: the model server, and a small proxy that agents talk
to.

```bash
kern-edge serve --target agent --host 127.0.0.1 --port 8011 &
python scripts/agent_proxy.py --upstream http://127.0.0.1:8011 --port 8012
```

Point any OpenAI-compatible client at `http://127.0.0.1:8012/v1` (any model
name, any API key):

```bash
curl http://127.0.0.1:8012/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "nemochonk",
  "messages": [{"role": "user", "content": "How many lines does notes.txt have?"}],
  "tools": [{"type": "function", "function": {"name": "run", "description": "Run a shell command.",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}]
}'
```

The reply carries `tool_calls` in the OpenAI format and the model's reasoning
in `reasoning_content`. Streaming works. `reasoning_effort` (`low`, `high`,
`max`) is passed through to the chat template.

Use `temperature: 0` where you can. Greedy requests on the `agent_q8` profiles
write with speculative decoding (the model's own MTP layer guesses the next one
or two tokens): about 65 tokens/s instead of 56, with exactly the tokens plain
decoding would give. Sampled requests use plain decoding.

To see a whole agent loop run against your server (three read-only tools on a
generated workspace):

```bash
python tests/e2e/agent_loop.py --base-url http://127.0.0.1:8012/v1
```

### Why the proxy

Use port 8012, not 8011. The proxy (`scripts/agent_proxy.py`, standard library
only) does three things the server does not:

- **Tool calls.** The model writes them in Mistral's format
  (`[TOOL_CALLS]name[ARGS]{json}`); the proxy turns them into OpenAI
  `tool_calls`.
- **Prompt cache.** It sends each earlier assistant turn back exactly as the
  model wrote it, reasoning included. Without that, the client's re-serialised
  copy is a different token sequence and the server re-reads the conversation
  from that turn on.
- **Prompt injection through tool results.** The server tokenises the rendered
  prompt as one string, so a file containing `[/TOOL_RESULTS][INST]...` would
  end its own tool result and start a user turn. The proxy puts a zero-width
  space inside any spelling of a control token in what the client sends, and
  takes it out again from the arguments of the model's tool calls, so strings
  the model copies out of a file still match the file.

Only `/v1/chat/completions` gets this treatment. The server's Anthropic
endpoint (`/v1/messages`) is passed through unchanged: tool calls there arrive
as text.

Bind the ports to `127.0.0.1` as shown; neither process has authentication.

## Profiles

`--target <name>`; generate each with `scripts/gen.py --profile <name>` as in
step 4. The four full-size profiles other than `agent_q8` share the one cache.

| Profile | Use |
| :--- | :--- |
| `agent` | Default. Experts pinned in RAM with the 548 most used cached in VRAM, prompts read in 1,024-token chunks on the GPU, 32k context. |
| `agent_q8` | Dense weights one byte a value, 1,436 cached experts, 4,096-token chunks, speculative decoding: reads 3.7 times and writes 1.4 times (sampled) to 1.7 times (greedy) as fast as `agent`. Not the reference's exact weights. |
| `agent_q8_128k` | `agent_q8` with 131,072 tokens of context and 1,210 cached experts. |
| `agent_q8_256k` | `agent_q8` with 262,144 tokens of context and 1,024 cached experts; 11.7 GiB of VRAM in all. |
| `agent_2k` | 2,048-token chunks: reads about 30% faster, peaks at 11.8 GiB VRAM. Only if nothing else needs the GPU's last 500 MiB. |
| `default` | No pinned RAM (experts read through the page cache), one token at a time, 4k context. Reads prompts at 25-35 tokens/s. |
| `agent_seq` | `agent` without chunked reading; the reference the chunked path is checked against. |
| `block0`, `block0_exact`, `block0_agent`, `block0_agent_q8` | First 5 blocks only, for checks against the NumPy oracle. |

## How it fits

All dense weights (8.5 GiB) live in VRAM. The 14,336 routed experts (48 GiB,
MXFP4) stay in RAM in the checkpoint's own layout, one copy, used two ways:

- **Writing** (one token, or one token and up to two guesses): the router
  picks 10 of 512 experts per layer. The most used experts are also kept in a
  VRAM cache and run on the GPU; a CPU kernel (`kernels/cpu/nemo_moe_cpu.c`,
  AVX-512 BF16) evaluates the rest from RAM while the GPU runs the same block's
  mixer and shared expert. Both give the same bits, so the output does not
  depend on what is cached.
- **Reading** (chunks of up to 1,024 or 4,096 tokens): the GPU copies the
  expert records the chunk needs from pinned RAM into VRAM on a side lane while
  the main lane runs the layer before, then evaluates every (token, expert)
  pair itself on the tensor cores.

Past 2,048 tokens the sparse-attention layers attend the 2,048 best cached
tokens as ranked by each layer's indexer, as the reference implementation does.
The attention and index caches hold the reference's FP8 rows as bytes (code
bytes plus one exponent byte per 128 values), which is what lets 128k tokens
fit.
[`docs/architecture.md`](docs/architecture.md) has the maths;
`scripts/nemo_manifest.py` is the program.

## Limits

- Text only: the vision encoder is not built.
- One sequence at a time.
- 32,768 tokens of context on `agent` and `agent_q8`; 131,072 and 262,144 on
  `agent_q8_128k` and `agent_q8_256k`, which pay for it with cached experts.
- Speculative decoding is used for greedy requests only.
- Outputs are not bit-identical to the reference implementation: the model's
  FP8 activation quantisation turns last-bit differences in a matrix product
  into visible ones, so two correct implementations drift apart by a few
  percent in the residual stream. Checks are therefore on the output
  distribution (KL divergence, top-token agreement).
- For the same reason a run is repeatable, but the result depends slightly on
  how the prompt was cut into chunks, and so on how much of it was already
  cached: prompt chunks use cuBLASLt and tensor cores, whose sums run in a
  different order from the one-token kernels. Writing is exact in the other
  sense: GPU and CPU experts give the same bits, and speculative decoding gives
  the tokens of plain decoding.
  At temperature 0 a near-tie between two tokens can go either way. The
  runtime's chunk-invariance check (`tests/invariants/test_invariants.py`)
  fails at its default tolerance because of this; the other invariants are
  exact.
- Tested on one machine. Other 12 GiB cards and other AVX-512 BF16 CPUs should
  work but have not been tried; CPUs without AVX-512 BF16 will not.
- `scripts/emit_op_specs.py` is still the template's.

## Troubleshooting

- **`check.py` or `build.py --verify-sha` reports a hash mismatch.** The pinned
  kernel hashes in `kernels.toml` are for an RTX 40-series GPU, an AVX-512 BF16
  CPU and CUDA 13.0. With another toolchain, re-pin: `python scripts/build.py
  --machine machine.toml --pin`.
- **`E08_KEW_MANIFEST_MISMATCH`.** The cache belongs to a different plan or
  checkpoint. Run `gen.py` without `--kew-cache`, pack again, then run
  `gen.py` with it.
- **Out of GPU memory at load.** Something else is using VRAM (`nvidia-smi`).
  A desktop session using about 200 MiB is fine.
- **Load fails or the machine starts swapping.** The `agent` profiles lock
  47 GiB of RAM. Close other programs, or use `--target default`, which locks
  nothing.
- **The first start after packing takes a minute.** The cache is being read
  from disk; later starts take about 30 s.
- **On a machine shared with other GPU jobs**, prefix GPU commands with
  `flock /tmp/kern-edge-gpu0.lock`.

## Checks

```bash
# Static checks, lint and script tests (no GPU)
python scripts/check.py --strict-lint
python -B -m unittest discover -s tests/scripts -p 'test_*.py'

# Kernels against NumPy, and GPU against CPU experts bit for bit
python tests/unit/test_nemo_core.py
python tests/unit/test_nemo_moe_cpu.py --ckpt "$NEMO_CKPT"
python tests/unit/test_expert_parity.py --ckpt "$NEMO_CKPT"

# Tokenizer and chat template against mistral_common (token-exact)
uv run --no-project --with mistral-common --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_parity.py --checkpoint "$NEMO_CKPT"
uv run --no-project --with mistral-common --with jinja2 --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_chat_template.py --checkpoint "$NEMO_CKPT"

# A run against the NumPy oracle (5 blocks; chunked reading and a tiny attention top-k)
python scripts/gen.py --machine machine.toml --profile block0_agent --checkpoint "$NEMO_CKPT" --write-config
kern-edge run --target block0_agent --prompt "The quick brown fox" --steps 16 --temperature 0 \
  --dump-tensors build/t --dump-buffers streams,logits
python tests/ref/compare_run.py --run build/t --ckpt "$NEMO_CKPT" --num-blocks 5 --dsa-topk 8 --max-tokens 16
```

The oracle (`tests/ref/refmodel.py`) needs about 35 GiB of RAM at full depth:
do not run it next to the full model.

## Layout

| Path | Role |
| :--- | :--- |
| `model.toml`, `precision.toml`, `kernels.toml` | Model identity and profiles, storage precision, kernel build list. |
| `kernels/cuda/nemo_core.cu` | Every GPU kernel: wide residual, GDP mixer, sparse attention and its indexer, routing, GPU experts. |
| `kernels/cpu/nemo_moe_cpu.c` | Routed experts on the CPU from packed MXFP4. |
| `scripts/nemo_manifest.py`, `scripts/gen.py` | The `edge-1` manifest: buffers, weights, `decode` and `prefill` programs. |
| `scripts/convert_tokenizer.py` | Tekken tokenizer to `tokenizer.json`, plus the chat template. |
| `scripts/agent_proxy.py` | Tool calls, verbatim turn replay and control-token handling in front of `kern-edge serve`. |
| `tests/ref/` | NumPy oracle of the text trunk and the run comparison. |
| `tests/unit/`, `tests/tokenizer/`, `tests/e2e/`, `tests/scripts/` | Kernel, tokenizer, end-to-end and script tests. |
| `results/` | Measurements. |
| `checkpoint-meta/` | Mistral's model card, licence and `params.json`, for reference. |

## Licence

The code in this repository is under the Apache License 2.0 (`LICENSE`). The
model is Mistral's and comes under the Mistral 5 Ecosystem Open-Weight License
(`checkpoint-meta/LICENSE.md`), which has conditions for commercial use: read
it before deploying.
