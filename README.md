# plm-batch-bench

A test bed for the efficiency of batched PLM (PTP) inference under vLLM. It keeps the bare minimum of the
`vllm_ptp` plugin: the fixed `k x k` round, the per-request round mask, many users per step on vLLM's
scheduler and paged KV cache. Every round computes what the real one computes, including the auxiliary
verify decode and the acceptance test. **Only the outcome is replaced: the number of accepted tokens is drawn
from a tokens/call distribution**, so throughput can be measured for any `k` and any acceptance profile
without a checkpoint. Weights are random (`load_format="dummy"`) and prompts are random token ids, so nothing is
downloaded.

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
| `--token-budget` | `max_num_batched_tokens` (default 16384). A step holds at most `budget / width` whole rounds, and a round it cuts short emits one token |

| `--match` | the acceptance test each round computes before the draw replaces its outcome: `relaxed` (nucleus 0.94, default) or `exact` |

Each user count runs twice on the same prompts. The warm pass fills the prefix cache and triggers
compilation and Triton autotuning for that batch shape; the iterate decode autotunes on its row count. The
second pass is timed. `bench.py` times every engine step in that pass: schedule, forward, round end, and
the drafts handed back to the scheduler. The engine runs in-process with synchronous scheduling, so a step's
wall time covers its GPU work. A step is *steady* when no request arrives in it, no request is in its first
round (which has one verify row), and it holds as many requests as any such step. Reported per row:

- `ms/call`: the mean wall time of a steady step, which is one forward over every round it holds. `median` is next to it
- `tok/s`: steady-state throughput. Full rounds count at the expected tokens/call of the distribution, and
  rounds the token budget cut short count at the one token they emit, divided by the steady steps' time.
  This keeps the sampling noise of the draws out of it
- `rounds/call`: rounds per steady step. Below `users` the token budget is the limit, and users take turns
- `ms/user rnd`: the time between one user's rounds, `ms/call * users / rounds/call`
- `e2e tok/s`: all generated tokens over the wall time of the timed pass, prefill and tail included
- `tok/call`: measured from vLLM's spec-decode counters. It is noisy for short runs
- `ttft ms`, `steady/steps`, `preempt`: mean time to first token, steady and total steps, and KV preemptions

`scripts/sweep.sbatch` runs the context length x users grid for AR and PLM on one CSCS clariden GH200 node.
`scripts/table.py <dir>` turns its results into markdown tables, and `scripts/latex_table.py <dir> --out table.png` into the image below.

## Baseline: one GH200 (clariden)

![context x users table](baseline/gh200/table.png)

1.3B architecture, fp16, `k = 10` (width 110), relaxed acceptance, the default histogram (4.83 tokens/call
expected), 128 tokens generated per user, token budget 16384, KV block size 64, one GPU per run. From job
4075741. The raw rows are in `baseline/gh200/`, and `scripts/latex_table.py` renders the image above. A
dash is a user count the KV cache cannot hold.

#### AR: tokens/s, all users

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 431 | 1652 | 5868 | 16081 | 28322 | 32561 |
| 4096 | 431 | 1591 | 4823 | 9770 | 13038 | – |
| 16384 | 394 | 1229 | 2661 | 3439 | – | – |
| 65536 | 313 | 685 | 881 | – | – | – |

#### AR: ms/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 2.32 | 2.42 | 2.73 | 3.98 | 9.04 | 31.45 |
| 4096 | 2.32 | 2.51 | 3.32 | 6.55 | 19.64 | – |
| 16384 | 2.54 | 3.26 | 6.01 | 18.61 | – | – |
| 65536 | 3.19 | 5.84 | 18.16 | – | – | – |

#### AR: rounds per call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 1 | 4 | 16 | 64 | 256 | 1024 |
| 4096 | 1 | 4 | 16 | 64 | 256 | – |
| 16384 | 1 | 4 | 16 | 64 | – | – |
| 65536 | 1 | 4 | 16 | – | – | – |

#### PTP k=10, relaxed: tokens/s, all users

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 426 | 1382 | 2245 | 2914 | 3050 | 3039 |
| 4096 | 286 | 781 | 1478 | 1890 | 1973 | – |
| 16384 | 358 | 315 | 530 | 607 | – | – |
| 65536 | 157 | 91 | 143 | – | – | – |

#### PTP k=10, relaxed: ms/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 11.33 | 13.97 | 34.38 | 105.99 | 234.51 | 235.36 |
| 4096 | 16.85 | 24.71 | 52.23 | 163.44 | 362.46 | – |
| 16384 | 13.50 | 61.32 | 145.56 | 508.35 | – | – |
| 65536 | 30.74 | 211.24 | 539.92 | – | – | – |

#### PTP k=10, relaxed: rounds per call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 1 | 4 | 16 | 64 | 149 | 149 |
| 4096 | 1 | 4 | 16 | 64 | 149 | – |
| 16384 | 1 | 4 | 16 | 64 | – | – |
| 65536 | 1 | 4 | 16 | – | – | – |

How far to trust it: a 1-user cell averages about 21 steps, and its ms/call moved by up to 15% between two
sweeps (12.9 against 11.3 ms at 1k, 14.4 against 16.9 ms at 4k). A lone round is host-bound, so it is
the noisiest cell. With 4 or more users the two sweeps agreed within a few percent.

What the baseline says:

- **A PLM call costs 4-5x an AR call even for one user.** At 1k context it is 11.3 ms against 2.3 ms. An earlier sweep that
  replaced the verify decode and acceptance test with an argmax estimated 6.8 ms, so they likely cost about 5 ms of it.
- **PLM stops scaling at a few users.** From 1 to 4 users, AR's ms/call barely moves while PLM's grows 4.5x at
  16k and 6.9x at 64k, so 4 users are slower in total than 1. Four users' rounds are only 440 rows. That
  looks like attention cost growing faster than linearly in users, not GEMM cost.
- **At 1k context, PLM tops out near 3.0k tok/s, against AR's 32.6k.**

## Default acceptance

`histograms/plm-1.3b-sft-relaxed-k10.json` holds the tokens/call histogram of the 1.3B PLM post-trained
checkpoint (`sl-1.3b-80b-ptp-stride32-repa-sft-tulu3-general-math`, the architecture in `models/plm-1.3b`).
It was measured on the 2120 prompts of the post-training validation split, 128 tokens each, at `k = 10` with
the `relaxed` rule (nucleus 0.94): 4.78 tokens/call. `histograms/plm-1.3b-sft-exact-k8.json` is the same
model under exact matching at `k = 8` (3.27 tokens/call).

Both histograms are censored at their own `k`. The last bin is `P(tokens/call >= k)`, so at a larger `--k`
the default distribution never emits more than 10 tokens per call.

## What is real and what is not

Real: the round's forward at full width (`k*k + k` rows per user) through FlexAttention with the PTP round
mask, the paged KV cache and its rollback by `num_rejected`, the per-request input layout (the checkpoint's
logit-Voronoi auxiliary embedding, logical positions), the round end (the iterate auxiliary decode of every
verify row, the relaxed nucleus or exact acceptance test, the argmax of every hypothesis row), vLLM's
scheduler, the prefix split into full KV blocks past 4096 tokens, and CUDA graphs.
`plm_batch_bench/auxiliary_ptp.py` and `iterate_assignment_ptp.py` are unmodified copies of the research tree's.

Not real:

- **The outcome of the acceptance test.** It is computed every round, and then the drawn count replaces it.
- **The weights.** They are random. The decode's iterate engine runs a fixed number of sweeps whatever the
  logits are, so its cost does not depend on them.
- **The tokens.** They mean nothing; only the counts matter.

## Layout

| file | role |
| --- | --- |
| `bench.py` | the benchmark |
| `plm_batch_bench/acceptance.py` | the tokens/call distribution, and the per-round draw |
| `plm_batch_bench/round.py` | per-request round state and the round layout |
| `plm_batch_bench/mask.py` | the batched round mask, one row of tables per request |
| `plm_batch_bench/batched.py` | what each request does in a step: round, first row, or prefill chunk |
| `plm_batch_bench/state.py` | per-step inputs: embeddings, positions, mask, attention metadata |
| `plm_batch_bench/sampler.py` | the round end in place of vLLM's rejection sampler: verify decode, acceptance test, then the draw |
| `plm_batch_bench/auxiliary_ptp.py`, `iterate_assignment_ptp.py` | the checkpoint's auxiliary scheme and its iterate decode engine, copied unmodified |
| `plm_batch_bench/speculator.py` | hands vLLM each request's next drafts. No second forward |
| `plm_batch_bench/patches.py` | the vLLM patches: the V2 runner for a custom speculator, the request index in the mask, full prefix blocks |

The plugin patches vLLM internals, so vLLM is pinned to 0.26.0. `pyproject.toml` takes the `+cu129` release
wheel, which runs on CUDA 12 drivers, together with torch from the cu128 index (x86_64 and aarch64).
