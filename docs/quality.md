# Checking that the speed-up did not cost quality

What "no degradation" means for this model, the tests that were run, their
results, and what was not tested. For the changes being checked, see
[optimizations.md](optimizations.md).

## Summary

- The optimised path and the unoptimised path give the same answers: 48 of 50
  on a GSM8K sample for both, with the same answer on all 50 questions.
- Both are equally close to an independent reference implementation.
- They do not produce identical numbers, and cannot: see the next section.
- One real defect was found by these checks and fixed. It was in the baseline
  too.

## Why "bit-identical" is not the test

The optimisations change which processor does the arithmetic and in what order.
Floating-point sums depend on order in their last digit. This model then
rounds its internal values to 8 bits at many points, which turns some last-digit
differences into visible ones. Two correct implementations of this model
therefore drift a few percent apart inside the network while predicting the
same words.

So the checks compare predictions, not raw numbers:

- **Top-token agreement**: do both pick the same next word?
- **KL divergence**: how far apart are the two probability distributions over
  the next word? 0 is identical; values around 0.01 are small.
- **Distance to an independent reference**: is the fast path any further from
  the reference than the slow path is?

## Four ways to say "close enough"

A numerical check states what counts as close enough in one of four ways. Open
a box for how each one works and how to read it; the graphs use made-up data.

| Kind of check | Where it appears in this document |
| :--- | :--- |
| Ideal-real equality | The case for tiling and tensor cores: the same sums in another order. It is argued from the code and backed by the FP64 checks, not proven with a tool. The bit-for-bit checks (speculation, byte caches, column matrices, GPU against CPU experts) are stronger still. |
| Worst-case error bound | Test 1 (largest error 1.7e-6); the tensor-core kernels (1.3e-7 and 2.2e-6, against a bound of 5e-6) |
| SQNR floor | Not used as a gate here; test 3 reports a relative distance instead |
| KL limit | Tests 2 and 4, the oracle checks in each round, and the runtime chunk-invariance check (limit 0.0001) |

<details>
<summary><b>Ideal-real equality</b>: exact equivalence, assuming infinite-precision arithmetic</summary>

It treats the original and the optimised computation as formulas over exact
real numbers and checks that they are the same function, by proof or by running
both at rising precision and watching the gap between them. It measures whether
a change only rearranges the maths (tiling, fused steps, a different order of
sums) rather than changing what is computed. If the gap keeps shrinking as
precision grows, the two are ideally equal and every remaining difference is
rounding; if it levels off, the optimisation changed the maths and the level is
roughly the size of the mistake.

<img src="img/ideal-real-equality.svg" alt="Gap between two computations against arithmetic precision, from FP16 to FP128. The ideally equal pair's gap falls steadily toward zero; the unequal pair's gap levels off at about 1e-4." width="640">

</details>

<details>
<summary><b>Worst-case error bound</b>: the largest error must stay under a fixed line</summary>

It runs a kernel on many inputs, compares every output with a high-precision
reference (FP64 here), and keeps the single largest error, usually relative to
the size of the values. It measures the worst the kernel did on the inputs
tried, which is what a tolerance such as this package's 5e-6 for the tensor-core
expert products is set against. A pass means every point sat under the bound:
one point above fails the test however small the rest, and a worst case far
above the typical error points to a particular input (zeros, tiny scales, long
sums) worth a look.

<img src="img/worst-case-bound.svg" alt="Relative error of each checked output on a log scale. All points sit below a dashed bound at 5e-6; the highest, 2.2e-6, is circled as the reported worst case. A dashed red circle above the bound marks where a single point would fail the test." width="640">

</details>

<details>
<summary><b>SQNR floor</b>: signal-to-quantisation-noise ratio, in decibels, must stay above a floor</summary>

It divides the power of the reference signal by the power of the error
(optimised minus reference) and states the ratio in decibels,
10·log10(signal ÷ error); every 6 dB is a factor of two in the size of the
error. It measures how much of a whole tensor is signal and how much is
rounding noise, which suits rounded data such as 8-bit weights or FP8 caches,
where single values are expected to be off. Higher is better: a check passes
while the SQNR stays above its floor, and a layer that drops well below its
neighbours is where precision is being lost.

<img src="img/sqnr-floor.svg" alt="SQNR per block of the network, between about 28 and 40 dB, with a dashed floor at 20 dB. One block dips to about 15 dB, below the floor, marking where precision is lost. A bracket shows that 6 dB means the error is twice as large." width="640">

</details>

<details>
<summary><b>KL limit</b>: Kullback-Leibler divergence between two next-token distributions must stay under a limit</summary>

It compares the two next-token probability distributions by summing
p·log(p/q) over the vocabulary, so a difference on a likely word counts far
more than one on a word the model would never pick. It measures how much a
change shifts what the model would say, and it is 0 only when the
distributions match. Read it against a limit: 0.001 to 0.01 is small, a lone
spike usually marks a near-tie between two candidates (as in test 4 below), and
values rising along a long prompt suggest error building up.

<img src="img/kl-limit.svg" alt="KL divergence at each of 40 token positions on a log scale, mostly between 0.0005 and 0.007, with a dashed limit at 0.1. One spike reaches 0.04, labelled as usually a near-tie between two tokens." width="640">

</details>

## The tests and their results

"Optimised" is the `agent` profile (prompt read in chunks, experts on the GPU).
"Unoptimised" is `agent_seq` (one token at a time, experts on the CPU) built
from the same code. The reference ("oracle") is a separate NumPy
implementation written from the published model source, `tests/ref/refmodel.py`.

| # | Test | Result |
| ---: | :--- | :--- |
| 1 | Each GPU and CPU kernel against plain NumPy maths | All pass; largest error 1.7e-6 |
| 2 | First 5 blocks against the oracle, chunked reading with long-context selection active, 203-token prompt | Same top token at 16 of 16 positions; KL at most 0.0067 |
| 3 | Full model, optimised and unoptimised each against the oracle, 74-token prompt, every token, every block | Equally far: 7.40% and 7.37% in the last block |
| 4 | Full model, optimised against unoptimised, 1,475-token prompt, next 40 tokens | Same top token at 38 of 40; mean KL 0.0075, max 0.040 |
| 5 | Same prompt twice on the optimised path | Identical, byte for byte |
| 6 | GSM8K, first 50 test questions, both paths | 48 of 50 on each; same answer on 50 of 50; same two misses |
| 7 | Find one line in a 25,713-token log | Correct (timestamp, error code, offset) |
| 8 | End-to-end agent task with tool calls, 18.9k tokens of context | Correct in 5 turns |
| 9 | Tokenizer and chat format against Mistral's own library | Token-exact: 21,876 texts and 11 tool-use conversations, 0 mismatches |

What each one rules out:

- **1** catches a wrong kernel. **2** catches kernels that are right alone but
  wired together wrongly, and checks that the long-context selection picks the
  same tokens as the reference (88 of 88 checked).
- **3** is the central result. If chunked reading lost accuracy, it would sit
  further from the oracle than the token-by-token path. It does not.
- **4** measures the two paths against each other directly. With KL no higher
  than 0.040, the two positions where the top token differs are ones where two
  candidates were close.
- **5** rules out timing-dependent results.
- **6** to **8** check that the differences in 3 and 4 do not change outcomes
  on tasks. In test 6 the wording of the reasoning differs between the paths on
  47 of 50 questions; the final answers do not differ on any.
- **9** checks the input side: a prompt reaches the model as the same tokens
  Mistral's tooling would produce.

## Second round: expert cache and one-byte dense weights

Results in [the measurements](../results/2026-12-20-cache-and-q8.md).

| Question | Check | Result |
| :--- | :--- | :--- |
| Can the output depend on what the expert cache holds? | GPU and CPU expert kernels compared bit for bit on synthetic and real experts (`tests/unit/test_expert_parity.py`) | 18 cases, all 1,105,920 outputs identical |
| | `kern-edge test invariants`, forced cache eviction, full depth | logits identical |
| Are the FP8 layers still exact in one-byte form? | `scripts/quantise_dense.py` compares every value with the definition | 1,082,130,432 values, 0 differences |
| How much do the 8-bit layers move the output? | 5 blocks against the reference, `block0_agent_q8` | KL mean 0.0020 (0.0012 without), top token 24 of 24 |
| | Full depth against the reference, 15 positions | KL mean 0.0061 (0.0060 without), top token 14 of 15 for both |
| | GSM8K, first 50 | 49 of 50 (48 of 50 before this work) |
| | Agent task and 25,713-token log question | both correct |

`agent_q8` is not the reference's exact model: 189 of its matrices are
rounded. On these samples the effect is within the spread between builds, but
the samples are small (15 positions, 50 questions).

## Third round: speculation, columns, tensor cores, byte caches

Results in [the measurements](../results/2026-12-21-speculation-and-tensor-cores.md).

| Question | Check | Result |
| :--- | :--- | :--- |
| Does speculation change the output? | Plain against speculative decoding, 300 tokens | identical, 300 of 300 |
| | Every kernel of a speculative step, 1 to 4 rows against single rows (`test_keep_rollback`, `test_spec`, the `q8_gemm` row tests) | bit-identical |
| Do the column-ordered expert matrices change anything? | Rewritten matrices read back against the checkpoint | 14,848 matrices, exact |
| | CPU and GPU, rows against columns (`test_expert_parity.py`, `test_nemo_moe_cpu.py`) | bit-identical |
| Do the byte caches change anything? | Attention and index kernels on byte rows against BF16 rows, zero rows and tiny scales included | bit-identical |
| | 5 blocks against the oracle (`block0_agent`) | unchanged: max KL 0.0030, top token 15 of 16 |
| How far are the tensor-core prompt kernels from exact? | Index scores against FP64 | 1.3e-7 relative, as good as the FP32 kernel |
| | Expert products against FP64 | 2.2e-6 relative (FP32 loop: under 2e-6) |
| | 5 blocks against the oracle (`block0_agent_q8`) | max KL 0.0105, mean 0.0024, top token 16 of 16, as before |
| Does it still answer correctly? | GSM8K, first 200, `agent_q8` | 193 of 200 (194 on the build before the tensor cores; the two agree on 198 answers) |
| | The same 200 on `agent` (exact weights) | 195 of 200 |
| | The same 200 on nemochonk-engine | 195 of 200 |
| | Log questions at 25,713, 100,071 and 251,486 tokens (answer near the end), and at 251,456 tokens with the answer at 10% and at 50% | all correct |

Decoding stays exact in the strong sense: GPU and CPU experts agree bit for
bit, so the output does not depend on the expert cache, and speculation gives
the plain tokens. Prompt chunks do not match one-token decoding bit for bit and
did not before this round either; the tensor cores change the order of their
sums again.

## A defect these checks found

Test 5 first failed: two identical runs disagreed. The cause was a race in the
kernel that picks experts, which occasionally gave a token a wrong set. The
same flaw was in the baseline's kernel. It is fixed in both; the test now
repeats routing 20 times.

## Known differences and gaps

- **Results depend slightly on how a prompt is split into chunks.** The same
  3,622-token prompt in 1,024-token and 2,048-token chunks: KL 0.012, and a
  different top token where two candidates stood at 27% and 24%. The cause is
  the GPU maths library (cuBLASLt) rounding differently for different batch
  sizes, amplified as described above. A request is repeatable; a request and
  the same text arriving across several turns may differ at a near-tie.
- **One runtime invariant fails at its default tolerance** for that reason
  (chunk invariance: symmetric KL 0.043 against a limit of 0.0001, same top
  token). Graph replay and cache eviction invariants pass exactly.
- **Not compared against a running reference.** vLLM cannot run this model on
  this machine, so the oracle is a reimplementation from its source.
- **Small samples.** 200 GSM8K questions, zero-shot, is a smoke test and not
  the published benchmark protocol. Five long-context retrievals (three with the
  answer near the end of the prompt, two with it at 10% and 50%), one agent
  task.
- **Not run**: GPU memory-error tooling (`compute-sanitizer`).

## Running the checks

Setup is in the [README](../README.md). GPU needed unless noted.

```bash
# 1. Kernels
python tests/unit/test_nemo_core.py
python tests/unit/test_nemo_moe_cpu.py --ckpt "$NEMO_CKPT"

# 2. Five blocks against the oracle
python scripts/gen.py --machine machine.toml --profile block0_agent --checkpoint "$NEMO_CKPT" --write-config
kern-edge run --target block0_agent --prompt "<text>" --steps 16 --temperature 0 \
  --dump-tensors build/t --dump-buffers streams,logits
python tests/ref/compare_run.py --run build/t --ckpt "$NEMO_CKPT" --num-blocks 5 --dsa-topk 8 --max-tokens 16

# 6. GSM8K on one path; repeat with --target agent_seq and compare
python tests/e2e/run_eval.py --mode batch --task-type gsm8k --dataset <gsm8k test parquet> \
  --chat --limit 50 --target agent --max-tokens 2048 --temperature 0 \
  --reasoning-open "[THINK]" --reasoning-close "[/THINK]" --out-jsonl build/gsm8k_agent.jsonl

# 8. Agent task (server and proxy running)
python tests/e2e/agent_loop.py --base-url http://127.0.0.1:8012/v1

# 9. Tokenizer and chat format (no GPU)
uv run --no-project --with mistral-common --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_parity.py --checkpoint "$NEMO_CKPT"
uv run --no-project --with mistral-common --with jinja2 --with "tokenizers==0.22.1" \
  python tests/tokenizer/check_chat_template.py --checkpoint "$NEMO_CKPT"
```

Tests 3 and 4 were run with per-block dumps (`--dump-after-call`) and ad-hoc
comparison scripts that are not in the repository; 7 was a single request to
the server. Full figures: [results/2026-12-20-agent-profile.md](../results/2026-12-20-agent-profile.md).

## Wording to use and to avoid

- Fine: "The optimised and unoptimised paths gave the same answers on every
  test task, and are equally close to a reference implementation."
- Avoid: "lossless", "bit-identical" or "identical output". Outputs differ in
  wording at near-ties.
- Avoid: "matches vLLM". That comparison was not run.
- Avoid quoting 96% as a GSM8K score. It is 48 of 50 on a smoke sample.
