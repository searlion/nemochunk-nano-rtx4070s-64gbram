# Speed-up over the baseline

What got faster, by how much, and how the numbers were measured. For what was
changed to get there, see [optimizations.md](optimizations.md); for the
evidence that quality held, see [quality.md](quality.md).

## Terms

- **Reading**: processing prompt tokens (system prompt, files, tool results).
  Often called prefill. Measured in tokens per second.
- **Writing**: generating output tokens, one at a time. Often called decode.
- **Baseline**: this repository's first complete build of the model on the same
  machine (commit `4c32b69`). It reads and writes one token at a time, with the
  routed experts evaluated on the CPU. It is not vLLM or Mistral's own stack:
  vLLM keeps the whole model in GPU memory, and the checkpoint is 59 GiB
  against 12 GiB of VRAM, so it does not run on this machine.
- **Optimised**: the `agent` profile at the current commit.

## Headline

Same machine (RTX 4070 SUPER 12 GiB, Ryzen 5 7600, 64 GB RAM), same weights,
same 3,622-token prompt, greedy decoding.

| | Baseline | Optimised | Change |
| :--- | ---: | ---: | ---: |
| Reading | 25-35 tokens/s | 360 tokens/s | about 10x |
| Reading, `agent_2k` profile | | 464 tokens/s | about 13x |
| Writing | 30.1-30.9 tokens/s | 34.3 tokens/s | about +12% |
| Context limit | 2,048 tokens | 32,768 tokens | 16x |

The baseline's reading speed is a range because it reads expert weights through
the operating system's file cache, which varies from run to run.

### Second round: expert cache and one-byte dense weights

Measured after the table above, same prompt
([measurements](../results/2026-12-20-cache-and-q8.md)).

| | Optimised (above) | `agent` now | `agent_q8` |
| :--- | ---: | ---: | ---: |
| Reading | 360 tokens/s | 334 tokens/s | 417 tokens/s |
| Writing | 34 tokens/s | 39 tokens/s | 51 tokens/s |
| 18,000-token tool result | 48.7 s | not rerun | 37.3 s |
| 25,713-token log question | 71.5 s | not rerun | 54.5 s |

`agent` still serves the checkpoint's exact weights; it writes faster and
reads slightly slower than before. `agent_q8` does not serve the exact
weights: say "8-bit dense weights" whenever its numbers are quoted.

### Third round: speculation, tensor cores, 128k context

Same prompt, warm (the second prompt of a process)
([measurements](../results/2026-12-21-speculation-and-tensor-cores.md)).

| | `agent_q8` before | `agent_q8` now | `agent_q8_128k` |
| :--- | ---: | ---: | ---: |
| Reading | 417 tokens/s | 1,829 tokens/s | 1,828 tokens/s |
| Writing, sampled | 51 tokens/s | 56 tokens/s | 56 tokens/s |
| Writing, greedy (speculative), 600 tokens through the server | | 64-69 tokens/s | 60-68 tokens/s |
| 25,713-token log question | 54.5 s | 15.0 s | 15.1 s |
| 100,071-token log question | over the limit | over the limit | 50.0 s |
| Agent task (5 turns) | 50.0 s | 18.7 s | 18.8 s |

`agent` (exact weights) now reads at 499 tokens/s; its writing speed did not
change (39 tokens/s; it has no speculation).

Against the baseline, `agent_q8` reads about 60 times and writes about twice as
fast; it is not the reference's exact model (see [quality.md](quality.md)).

## What it means for an agent

Agent sessions are dominated by reading: each tool result is new prompt text,
and the conversation grows every turn. Measured on the end-to-end agent test
(5 turns, 18.9k tokens of context at the end):

| | Baseline | Optimised |
| :--- | ---: | ---: |
| Turn that reads an 18,076-token tool result | about 8.6 min (estimated: 18,076 tokens at 35 tokens/s) | 48.7 s (measured) |
| Follow-up turn adding 52 tokens to an 18.5k-token conversation | | 1.4 s (measured; 99.7% of the prompt reused from cache) |
| Whole task | | 65 s (measured) |

The baseline could not run this task at all: its context limit was 2,048
tokens. The estimate only shows the scale.

## Speed does not fall off with context

Measured with the runtime's benchmark on synthetic tokens:

| | At 4k context | At 32k context |
| :--- | ---: | ---: |
| Reading 4,096 tokens | 446 tokens/s | 416 tokens/s |
| Writing | 34.1 tokens/s | 33.3 tokens/s |

Synthetic tokens use fewer distinct experts than real text, so reading is a
little faster here than in the headline table.

## Cost

- 47 GiB of RAM is locked while the model runs (the baseline locked none).
- VRAM use rises to 11.3 GiB of 12 (11.8 GiB for `agent_2k`).
- Load takes about 30 s, or about 55 s when the cache file is not yet in memory.

## How the numbers were taken

- Reading and writing speed: `kern-edge run --target <profile> --prompt <text>
  --steps 40 --temperature 0`, fields `prefill_tok_s` and `decode_median_ms`
  of its JSON report.
- Context scaling: `kern-edge bench --target agent --workload workloads/serve.toml`.
- Agent task: `python tests/e2e/agent_loop.py --base-url http://127.0.0.1:8012/v1`
  against the server and proxy.
- To measure the unoptimised path on the current code, use `--target agent_seq`
  (one token at a time, experts in locked RAM: 35.4 tokens/s reading) or
  `--target default` (experts through the file cache, as in the baseline).

One machine, one run each unless a range is given. Full tables:
[results/2026-12-20-agent-profile.md](../results/2026-12-20-agent-profile.md).

## Wording to use and to avoid

- Fine: "about 10x faster prompt processing than the project's own first build,
  on the same hardware."
- Fine: "with 8-bit dense weights, about 1,800 prompt tokens/s and 65 generated
  tokens/s (greedy) on an RTX 4070 SUPER with 64 GB of RAM."
- Avoid: "10x faster than vLLM" or "than Mistral's implementation". No such
  comparison was made.
- Avoid: "34 tokens/s" without saying it is the writing speed. Reading and
  writing differ by a factor of ten.
