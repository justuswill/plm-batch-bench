# plm-batch-bench

A test bed for the efficiency of batched PLM (PTP) inference under vLLM. It keeps the bare minimum of the
`vllm_ptp` plugin: the fixed `k x k` round, the per-request round mask, many users per step on vLLM's
scheduler and paged KV cache. Every round computes what the real one computes, including the auxiliary
verify decode and the acceptance test. **Only the outcome is replaced: the number of accepted tokens is drawn
from a tokens/call distribution**, so throughput can be measured for any `k` and any acceptance profile
without a checkpoint. Weights are random (`load_format="dummy"`) and prompts are random token ids, so nothing is
downloaded.

## Status

Setup for every number here: one GH200, the 1.3B model in fp16, the default histogram (4.83 tokens/call at `k = 10`),
and 128 tokens generated per user. AR is vLLM's plain autoregression on the same engine settings, with async scheduling.

- **At one user the per-call overhead is small.** At `k = 10` and 1k context a call costs 1.84 ms against AR's 1.52 ms
  (+22%), so one user gets 3.97x AR's tok/s. At `k = 4` the overhead is 4-17% at every context.
- **PLM beats AR in total tok/s everywhere except at short context with many users.** With the best `k` for each cell:
  - up to 16 users, at any context, PLM is 1.9-4.0x AR;
  - at 16k-64k context, for every user count the KV cache holds, it is 2.0-2.6x AR;
  - at 1k context with 256 or more users, AR wins slightly (PLM is 0.92-0.95x AR).
- **The best total tok/s comes at many users, as it does for AR.** At 1k context, AR reaches 44.9k tok/s and PLM 41.1k
  (at `k = 2`), both at 1024 users.
- **The best `k` falls as users and context grow**, from 10 at one user and short context to 2-5 at many users.
  `scripts/recommend_k.py` picks it for any context, user count and acceptance distribution. It uses a step-time model
  fitted to the measurements, with a median error of 2.4% over 320 measured cells.

Compared with where this repo started (`baseline/gh200/`: synchronous scheduling and FlexAttention), PLM at `k = 10`
went from 11.3 to 1.84 ms/call at one user and 1k context, and from 211 to 18 ms at 4 users and 64k context.

### Measured: total tok/s, best `k` per cell (PLM / AR)

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1k | k=10: 2616 (3.97x) | k=5: 7237 (2.87x) | k=3: 17137 (1.87x) | k=2: 31019 (1.26x) | k=2: 37340 (0.95x) | k=2: 41096 (0.92x) |
| 4k | k=10: 2301 (3.63x) | k=5: 6340 (2.77x) | k=4: 12862 (1.95x) | k=3: 15859 (1.36x) | k=3: 17261 (1.23x) | – |
| 16k | k=7: 1844 (3.46x) | k=5: 4731 (2.86x) | k=5: 6844 (2.25x) | k=5: 7510 (2.01x) | – | – |
| 64k | k=5: 1286 (3.11x) | k=5: 2084 (2.73x) | k=5: 2450 (2.58x) | – | – | – |

A dash is a user count the KV cache cannot hold. The sweep covered `k` = 2-8, 10, 12 and 14. The raw rows of every run
are in `sweeps/gh200/`, one file per mode, `k` and context.

### Measured: AR

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| tok/s 1k | 659 | 2526 | 9160 | 24538 | 39504 | 44864 |
| tok/s 4k | 634 | 2289 | 6581 | 11632 | 14081 | – |
| tok/s 16k | 534 | 1653 | 3047 | 3733 | – | – |
| tok/s 64k | 413 | 764 | 950 | – | – | – |
| ms/call 1k | 1.52 | 1.58 | 1.75 | 2.61 | 6.48 | 22.82 |
| ms/call 4k | 1.58 | 1.75 | 2.43 | 5.50 | 18.18 | – |
| ms/call 16k | 1.87 | 2.42 | 5.25 | 17.14 | – | – |
| ms/call 64k | 2.42 | 5.23 | 16.84 | – | – | – |

### Measured: PLM at `k = 10` and `k = 4`

Each cell is ms/call. Where the step holds every user, the bracket gives the overhead over AR's ms/call. At `k = 10` a
step holds at most 149 rounds (token budget 16384), and at `k = 4` at most 820. Beyond that, users take turns.

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| k=10, 1k | 1.84 (+22%) | 3.04 (+92%) | 9.96 (+470%) | 38.8 (+1389%) | 85.4 | 85.7 |
| k=10, 4k | 2.10 (+33%) | 3.67 (+110%) | 12.95 (+433%) | 52.1 (+846%) | 109.5 | – |
| k=10, 16k | 2.77 (+48%) | 6.59 (+172%) | 24.3 (+363%) | 98.3 (+473%) | – | – |
| k=10, 64k | 5.42 (+124%) | 17.95 (+243%) | 69.3 (+311%) | – | – | – |
| k=4, 1k | 1.66 (+9%) | 1.90 (+20%) | 2.92 (+67%) | 8.47 (+225%) | 31.0 (+378%) | 96.0 |
| k=4, 4k | 1.85 (+17%) | 2.12 (+22%) | 3.74 (+54%) | 12.3 (+124%) | 46.4 (+155%) | – |
| k=4, 16k | 1.95 (+4%) | 2.82 (+16%) | 7.52 (+43%) | 26.1 (+52%) | – | – |
| k=4, 64k | 2.65 (+10%) | 6.44 (+23%) | 21.6 (+28%) | – | – | – |

A round of `k` pays off while its overhead stays under the break-even of `E[tokens/call] - 1`. That is +383% at
`k = 10` (4.83 tokens/call) and +201% at `k = 4` (3.01 tokens/call).

## What the numbers say

- **AR leaves compute unused until many users.** An AR step reads the weights, plus the KV cache for one row per user.
  Up to about 16 users at 1k context, its time hardly depends on how many rows it holds. A PLM round of `k*k + k` rows
  rides on that same read: at one user, 110 rows cost 0.3 ms more than one row.
- **Once the GEMMs are compute bound, a row costs PLM and AR the same.** PLM then pays `k*k + k` rows for
  `E[tokens/call]` tokens: 4.83 / 110 tokens per row at `k = 10`, and 1.7 / 6 at `k = 2`, against AR's 1.
  Where compute binds (short context, many users), PLM therefore needs a small `k`. Even then, at 1k context it ends a
  little below AR from about 256 users.
- **At long context the KV read dominates AR's cost, and PLM spreads it over more rows.** A round reads each user's KV
  once for all of its rows. At 16k-64k context PLM keeps a 2-2.6x lead at every user count the cache holds. `k = 5` is
  best almost everywhere here: at larger `k`, attention over the round's rows costs more than the extra tokens bring.
- **The default histogram is censored at 10.** Every `k` above 10 gets the same tokens/call as `k = 10`, so it can only
  lose. The sweep therefore says nothing about `k > 10` with a better acceptance profile; the cost model below does.

## Choosing `k`: the step-time model

`scripts/cost_model.py` fits one formula for the wall time of an engine step to the sweep.
`scripts/cost_model_gh200.json` holds the fit:

```
ms/step = overhead + smooth_max(weights read, gemm per row * R * W) + smooth_max(kv per token * R * S, attention per row-key * R * W_tile * S)
```

| symbol | meaning |
|---|---|
| `R` | rounds in the step: every user, until the token budget binds at `ceil(16384 / W)` rounds |
| `W` | the round's width, `k*k + k` (AR: `W = 1`) |
| `S` | the mean context while generating |
| `W_tile` | `W` padded to whole FlashAttention query tiles at long context |
| `smooth_max(a, b)` | `(a^p + b^p)^(1/p)`, with `p` fitted |

| parameter | PLM | AR |
|---|---|---|
| overhead (ms) | 0.957 | 1.085 |
| weights read (ms) | 0.678 | 0.422 |
| GEMM per row (ms) | 0.00485 | 0.00551 |
| KV read per token (ms) | 1.29e-5 | 1.45e-5 |
| attention per row and key (ms) | 4.54e-7 | – |

Fit error on ms/step:

| model | median | max |
|---|---|---|
| PLM, all 320 cells | 2.4% | 13.2% |
| PLM, leaving out one `k` or one context at a time | 2.6% | – |
| AR | 1.0% | – |

Throughput then follows from the acceptance distribution: `tok/s = 1000 * R * E[min(correct, k - 1) + 1] / ms/step`.
The model's best `k` matched the measured best in 28 of 32 cells. In the other 4, the two are within 3% of each other.

```bash
python3 scripts/recommend_k.py                                                         # default histogram, context x users grid
python3 scripts/recommend_k.py --context 4096 --users 64                               # every k at one cell
python3 scripts/recommend_k.py --distribution 0.3,0.2,0.2,0.1,0.2 --context 16384 --users 1 8 64   # P(0, 1, 2, ... correct)
python3 scripts/recommend_k.py --tokens-per-call histograms/plm-1.3b-sft-exact-k8.json
python3 scripts/cost_model.py sweeps/gh200                                             # refit from a sweep
```

Recommended `k` for the default histogram, from the model (PLM tok/s over AR in brackets):

| context | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1k | 10 (3.95x) | 8 (3.41x) | 6 (2.87x) | 4 (2.34x) | 3 (1.87x) | 3 (1.48x) | 2 (1.23x) | 2 (1.07x) | 2 (0.98x) | 2 (0.94x) | 2 (0.91x) |
| 4k | 9 (3.75x) | 7 (3.27x) | 5 (2.83x) | 5 (2.38x) | 4 (1.94x) | 3 (1.60x) | 3 (1.41x) | 3 (1.31x) | 3 (1.26x) | – | – |
| 16k | 7 (3.32x) | 5 (3.00x) | 5 (2.81x) | 5 (2.53x) | 5 (2.26x) | 5 (2.08x) | 5 (1.99x) | – | – | – | – |
| 64k | 5 (3.00x) | 5 (2.90x) | 5 (2.79x) | 5 (2.68x) | 5 (2.59x) | – | – | – | – | – | – |

The recommender marks the runner-up as a near tie when it is within 5%, about twice the model's error. Many
neighbouring `k` are near ties. The fit holds for this GPU, model size and engine settings only; refit on a new sweep
for anything else.

## How it got here

The starting point spent its time in three places:

- **FlexAttention** evaluated the PTP mask per element on every partly masked block. It was the largest GPU cost from
  64 users at 1k context up to 64k context.
- **Host-side launches:** the round end and per-request host code made about 900 kernel launches per step. A one-user
  step left the GPU idle 90% of the time.
- **PIECEWISE CUDA graphs**, with attention running eagerly between the pieces.

The changes, by part of the step:

- **Attention is split at each request's offset** (`split_attention.py`, `round_attention.py`,
  `paged_round_attention.py`).
  - The confirmed prefix needs no mask, so it runs on paged FlashAttention: FA3, or FA4 with 128-row tiles and KV
    splits that fill the GPU's last wave.
  - Only the step's own keys need the round mask. A small Triton kernel handles them and merges both halves by
    log-sum-exp.
  - At short context (`max_model_len` up to 2048), one Triton kernel does both halves, walking the prefix pages
    itself. When a step has few tiles, it splits the keys over many programs.
  - From a `max_model_len` of 2048, KV blocks hold 128 tokens, so FA4 reads one page per tile.
- **The round end runs as one CUDA graph per round count** (`round_end.py`, `round_kernels.py`, `iterate_fast_ptp.py`,
  `iterate_fused_ptp.py`, `exact_topk.py`). The verify decode, the nucleus test and the hypothesis argmax are fused
  kernels over all users' rows at once. The graphs are captured lazily, one per number of full rounds, in one memory
  pool.
- **Host and scheduling** (`state.py`, `round.py`, `batched.py`, `round_inputs*.py`, `pinned_staging.py`):
  - round state is struct-of-arrays on the device, indexed by vLLM's request slot;
  - planning is vectorized, one kernel builds the inputs, and the staging buffers are persistent;
  - vLLM's async scheduling plans the next step while the GPU runs the current one;
  - FULL CUDA graphs are captured for every whole number of rounds up to the token budget;
  - the token budget is rounded to whole rounds, so no round is cut short.
- **Forward kernels at small and large row counts** (`rope_kv.py`, `small_gemm.py`, `pdl.py`, `fused_swiglu.py`):
  - rope and the KV write are one kernel;
  - up to 256 rows, the projections run on quack GEMMs with tiles picked for few rows, and the layer's kernels launch
    with programmatic dependent launch (PDL) so their prologues overlap;
  - from 1024 rows, SwiGLU runs in the epilogue of the gate/up GEMM.
- **Measurement.** Every engine step is timed, and only steady steps count (see [What bench.py reports](#what-benchpy-reports)).
  AR now runs with async scheduling too, which makes it about 1.5x faster at one user than in the baseline table.

### Correctness gates

Every change was checked against the starting point with `parity.py`. It uses seeded N(0, 0.02) weights, with the
draws keyed by prompt and position.

- **A change that keeps every kernel's arithmetic** (host code, planning, graphs, scheduling) must give the same tokens
  for all 30 users: `python parity.py --out mine.json --compare reference.json`.
- **A change of kernel arithmetic** flips near-tie argmaxes, and from then on the two runs see different inputs. Such
  changes are judged in lockstep with a teacher (`plm_batch_bench/teacher.py`):
  - a reference run records every row's argmax, max logit and verify decode (`--teacher record:PATH`);
  - the new run compares its own values, then continues on the reference's tokens (`--teacher replay:PATH`).

  The envelope of a correct change is the reference's own eager-vs-graphs difference:

  | metric | envelope | final code, `k = 10` | final code, `k = 4` |
  |---|---|---|---|
  | row argmax agreement | ≥ 0.991 | 0.9934 | 0.9928 |
  | verify agreement | ≥ 0.974 | 0.9794-0.9799 | 0.9825 |
  | mean \|Δ row max logit\| | ≤ 0.0025 | 0.0020 | 0.0023 |
- **Component checks.** `PTP_ATTENTION=check` (eager) runs FlexAttention and an fp32 reference beside every attention
  call and reports the largest difference. `scripts/check_split_attention.py` and `scripts/roundend_check.py` check the
  attention and round-end kernels on their own.

## Open ends

- **Short context with many users** is the one regime where AR wins (0.91-0.95x at 1k context from 256 users). It is
  GEMM bound: `k = 2` spends 6 rows on 1.7 tokens. Faster kernels won't change that; fewer rows per token would.
- **`k = 10` at 16-64 users and short context** pays +430-1390% over AR, above its +383% break-even. A smaller `k` is
  better there, as the recommender says.
- **Ideas not followed through:**
  - an FA4 variant that keeps Q in registers, for `k = 10` at 16k-64k;
  - prefetching page indices in the fused attention kernel;
  - folding the norms into quack's GEMM epilogues;
  - PDL through FA4 and its combine step, which currently break the launch chain at long context;
  - the fused attention for `k = 4` at 820 short requests, which is bound by its prefix KV reads.
- **Memory.** vLLM's memory profiling does not account for the round-end graphs, so the engine ends up near 95 of
  95 GiB against its 85.5 GiB target. It has not failed, but a larger token budget or model may.
- **`k > 10`** uses the `k = 10` histogram censored at 10. Measure a histogram at the larger `k` before trusting a
  recommendation there.
- **Noise:**
  - the GPU runs at its power cap (about 525 W) in many-user cells;
  - GPUs differ by a few percent;
  - a few processes show occasional slow steps, which raise the mean ms/call but not the median.

  Compare A/Bs interleaved on one GPU (`scripts/cluster/abab`).
- **Compile cache.** vLLM's compile-cache key does not see the monkeypatched forward or the PDL inductor setting.
  After changing kernel code, clear `VLLM_CACHE_ROOT` or set `VLLM_DISABLE_COMPILE_CACHE=1`.

## Run

```bash
uv sync
uv run python bench.py --k 10 --users 1 16 64 256 --prompt-length 1000         # PLM, default histogram
uv run python bench.py --k 7 --tokens-per-call 0.4,0.2,0.1,0.1,0.1,0.05,0.05     # any distribution over 1..k tokens/call
uv run python bench.py --ar --users 1 16 64 256 --prompt-length 1000            # plain autoregression, same model
```

| flag | meaning |
| --- | --- |
| `--k` | future tokens per round: `k` verify rows plus `k` hypothesis blocks of `k` rows, width `k*k + k` |
| `--tokens-per-call` | a histogram JSON (`{"tokens_per_call": {"1": count, ...}}`) or comma-separated weights for 1, 2, ... tokens/call. Mass beyond `k` is moved onto `k` |
| `--model` | a directory holding a PTP `config.json`: `models/plm-1.3b` (default) or `models/plm-3b` |
| `--users` | the batch sizes to measure. Any above what the KV cache holds are skipped |
| `--prompt-length`, `--generate` | the context per user, and the tokens generated per user (default 128) |
| `--token-budget` | `max_num_batched_tokens` (default 16384), rounded up to whole rounds (16390, 149 rounds, at `k = 10`), capped at whole rounds of `max_num_seqs * max_model_len` |
| `--match` | the acceptance test each round computes before the draw replaces its outcome: `relaxed` (nucleus 0.94, default) or `exact` |
| `--async-scheduling` | vLLM's async scheduling, default on; `--no-async-scheduling` for the synchronous engine |
| `--round-graphs` | PTP: capture FULL CUDA graphs for every whole number of rounds up to the token budget, not only vLLM's sizes up to 512 tokens (default on). About 2 GiB of graph memory |
| `--block-size` | KV block size: 128 when `max_model_len` is 2048 or more, else 64 |

Environment switches, for checks and A/Bs (every default is the fast path):

| variable | meaning |
| --- | --- |
| `PTP_ATTENTION` | `split` (default), `flex` (FlexAttention under the round mask, the original path), or `check` (eager only) |
| `PTP_PREFIX_KERNEL` | the prefix half's kernel: `auto` (default), `fa3`, `fa4`, or `fused` (`paged_round_attention` for both halves at any context) |
| `PLM_ROUND_END_GRAPHS` | `0` runs the same round-end kernels eagerly |
| `PLM_FUSED_SWIGLU` | `0` keeps vLLM's MLP |
| `PLM_SMALL_GEMM` | `0` keeps cuBLAS for every projection |
| `PLM_PDL` | `0` turns programmatic dependent launch off |
| `PLM_TEACHER` | `record:PATH` or `replay:PATH`, the lockstep teacher (set by `parity.py --teacher`) |

### What bench.py reports

Each user count runs twice on the same prompts. The warm pass fills the prefix cache and triggers compilation and
autotuning; the second pass is timed, every engine step of it. With async scheduling, an engine call launches the next
step and then collects the previous one, so its wall time is the period that step took.

A step counts as *steady* when all of these hold:
- no request arrives in it;
- no request is in its first round (which has one verify row);
- no request is in the extra round that async scheduling runs past a user's last token;
- it holds as many requests as any such step.

Columns:

- `ms/call`: the mean wall time of a steady step, which is one forward over every round it holds. `median` is next to it
- `tok/s`: full rounds counted at the expected tokens/call of the distribution, and rounds the budget cut short at one
  token, over the steady steps' time. This keeps the sampling noise of the draws out of it
- `rounds/call`: rounds per steady step. Below `users`, the token budget is the limit and users take turns
- `ms/user rnd`: the time between one user's rounds, `ms/call * users / rounds/call`
- `e2e tok/s`: all generated tokens over the wall time of the timed pass, prefill and tail included
- `tok/call`: measured from vLLM's spec-decode counters; noisy for short runs
- `ttft ms`, `steady/steps`, `preempt`: the mean time to first token, the steady and total step counts, and the KV
  preemptions

## What is real and what is not

Real:
- the round's forward at full width (`k*k + k` rows per user) under the PTP round mask;
- the paged KV cache and its rollback by `num_rejected`;
- the per-request input layout: the checkpoint's logit-Voronoi auxiliary embedding and logical positions;
- the round end: the iterate auxiliary decode of every verify row, the relaxed nucleus or exact acceptance test, and
  the argmax of every hypothesis row;
- vLLM's scheduler, and CUDA graphs.

`plm_batch_bench/auxiliary_ptp.py` and `iterate_assignment_ptp.py` are the research tree's reference scheme. The fused
engines in `iterate_fast_ptp.py` and `iterate_fused_ptp.py` compute the same decode.

Not real:

- **The outcome of the acceptance test.** It is computed every round, and then the drawn count replaces it.
- **The weights.** They are random. The decode's iterate engine runs a fixed number of sweeps whatever the
  logits are, so its cost does not depend on them.
- **The tokens.** They mean nothing; only the counts matter.

### Default acceptance

`histograms/plm-1.3b-sft-relaxed-k10.json` is the tokens/call histogram of the 1.3B PLM post-trained checkpoint
`sl-1.3b-80b-ptp-stride32-repa-sft-tulu3-general-math` (its architecture is in `models/plm-1.3b`). It was measured at
`k = 10` with the relaxed rule (nucleus 0.94), on the 2120 prompts of the post-training validation split, 128 tokens
each: 4.78 tokens/call.

`histograms/plm-1.3b-sft-exact-k8.json` is the same model under exact matching at `k = 8` (3.27 tokens/call).

Both histograms are censored at their own `k`: the last bin is `P(tokens/call >= k)`.

## Layout

| file | role |
| --- | --- |
| `bench.py` | the benchmark |
| `parity.py` | the correctness gate: token parity against a reference, or lockstep teacher replay |
| `plm_batch_bench/acceptance.py` | the tokens/call distribution, and the per-round draw |
| `plm_batch_bench/round.py`, `batched.py`, `state.py` | round state per request slot, what each request does in a step, the step's inputs and attention metadata |
| `plm_batch_bench/round_inputs.py`, `round_inputs_kernels.py`, `pinned_staging.py` | the round inputs built on the device, persistent host staging |
| `plm_batch_bench/mask.py` | the batched round mask (the FlexAttention path and the round kernels' tables) |
| `plm_batch_bench/split_attention.py`, `round_attention.py`, `paged_round_attention.py`, `attention_check.py` | the split attention, the round-key kernel, the fused short-context kernel, and the check mode |
| `plm_batch_bench/sampler.py`, `round_end.py`, `round_kernels.py`, `exact_topk.py` | the round end (verify decode, acceptance test, argmax, then the draw), its CUDA graphs and kernels |
| `plm_batch_bench/auxiliary_ptp.py`, `iterate_assignment_ptp.py`, `iterate_fast_ptp.py`, `iterate_fused_ptp.py` | the checkpoint's auxiliary scheme and its iterate decode engines |
| `plm_batch_bench/model.py`, `rope_kv.py`, `small_gemm.py`, `pdl.py`, `fused_swiglu.py` | the PTP model and its fused forward kernels |
| `plm_batch_bench/speculator.py` | hands vLLM each request's next drafts. No second forward |
| `plm_batch_bench/patches.py` | the vLLM patches: the V2 runner for a custom speculator, async scheduling with device drafts, graph sizes |
| `plm_batch_bench/teacher.py`, `parity_weights.py` | the lockstep teacher, and the seeded weights for `parity.py` |
| `scripts/cost_model.py`, `cost_model_gh200.json`, `recommend_k.py` | the step-time model, its GH200 fit, and the `k` recommender |
| `scripts/profile_cell.py`, `host_profile.py` | the torch profiler over one cell; host time per step |
| `scripts/table.py`, `latex_table.py` | markdown tables and the table image from a directory of bench JSON |
| `scripts/cluster/` | for CSCS clariden. `cssh`, `sync`: ssh and rsync through the jump host. `launch`: one command on an exclusively leased GH200 of a holder job. `abab`: an interleaved A/B on one GPU. `grid`: the context x users grid, one GPU per context |
| `sweeps/gh200/` | the final `k` sweep and AR, one JSON per mode, `k` and context |
| `baseline/gh200/` | the starting point's tables (synchronous scheduling, FlexAttention) |

The plugin patches vLLM internals, so vLLM is pinned to 0.26.0. `pyproject.toml` takes the `+cu129` release wheel,
which runs on CUDA 12 drivers, with torch from the cu128 index (x86_64 and aarch64). quack and the CuTe FA4 kernels
come with vLLM.
