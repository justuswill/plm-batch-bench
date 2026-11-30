# plm-batch-bench

A test bed for the efficiency of batched PLM (PTP) inference under vLLM. It keeps the bare minimum of the
`vllm_ptp` plugin: the fixed `k x k` round, the per-request round mask, many users per step on vLLM's
scheduler and paged KV cache. One thing is replaced. **Acceptance is not computed. It is drawn from a
tokens/call distribution**, so throughput can be measured for any `k` and any acceptance profile without a
checkpoint. Weights are random (`load_format="dummy"`) and prompts are random token ids, so nothing is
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

Each user count runs twice on the same prompts. The first pass generates one token and fills the prefix
cache. The second pass is timed and is almost pure decode. Reported per row:

- `tok/s`: decode tokens over the window from the first user's first token to the last user's last token, all users together
- `tok/s/user`: each user's own decode rate, averaged over users
- `ms/call`: one round (one forward) as one user sees it, `tokens/call / (tok/s/user)`
- `e2e tok/s`: all generated tokens over the wall time of the timed pass
- `tok/call`: measured from vLLM's spec-decode counters. If it falls below the expected value printed at
  start, rounds are being cut short by the token budget
- `ttft ms`, `preempt`: mean time to first token, and KV preemptions during the timed pass

`scripts/sweep.sbatch` runs the context length x users grid for AR and PLM on one CSCS clariden GH200 node.
`scripts/table.py <dir>` turns its results into the tables below.

## Baseline: one GH200 (clariden)

1.3B architecture, fp16, `k = 10` (width 110), the default histogram (4.83 tokens/call expected), 128 tokens
generated per user, token budget 16384, KV block size 64. Each run had a GPU of its own. Jobs 4075160 (PTP)
and 4075530 (AR); the raw rows are in `baseline/gh200/`. A dash is a user count the KV cache cannot hold.

Throughput is normalised to the expected tokens/call. A short run draws few rounds, so its measured
tokens/call is noisy (last table), and its raw `tok/s` with it. Past `budget / width = 148` users a step
cannot hold every round, so users take turns. Their `ms/call` is then the time between a user's own rounds,
not the time of one forward.

#### AR: decode tokens/s, all users, at the expected tokens/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 408 | 1583 | 5603 | 15140 | 26776 | 28660 |
| 4096 | 398 | 1466 | 4467 | 9410 | 12689 | – |
| 16384 | 381 | 1196 | 2622 | 3463 | – | – |
| 65536 | 302 | 674 | 890 | – | – | – |

#### AR: ms/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 2.45 | 2.53 | 2.86 | 4.23 | 9.56 | 33.75 |
| 4096 | 2.51 | 2.73 | 3.58 | 6.80 | 20.17 | – |
| 16384 | 2.62 | 3.34 | 6.10 | 18.48 | – | – |
| 65536 | 3.31 | 5.93 | 17.98 | – | – | – |

#### PTP k=10: decode tokens/s, all users, at the expected tokens/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 714 | 1282 | 2185 | 2731 | 2963 | 2950 |
| 4096 | 519 | 778 | 999 | 1803 | 1934 | – |
| 16384 | 401 | 311 | 500 | 583 | – | – |
| 65536 | 158 | 92 | 137 | – | – | – |

#### PTP k=10: ms/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 6.76 | 12.77 | 31.73 | 100.95 | 283.89 | 238.75 |
| 4096 | 9.29 | 21.58 | 72.78 | 154.83 | 436.14 | – |
| 16384 | 12.03 | 56.32 | 142.87 | 483.29 | – | – |
| 65536 | 30.54 | 195.32 | 523.27 | – | – | – |

#### PTP k=10: measured tokens/call

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| 1024 | 5.77 | 4.31 | 4.65 | 4.72 | 4.70 | 4.63 |
| 4096 | 5.77 | 4.31 | 4.65 | 4.72 | 4.70 | – |
| 16384 | 5.77 | 4.31 | 4.65 | 4.72 | – | – |
| 65536 | 5.77 | 4.31 | 4.65 | – | – | – |

What the baseline says:

- **PTP stops scaling at a few users.** AR's ms/call barely moves from 1 to 4 users at any context. PTP's
  doubles at 1k context and grows 4.7x at 16k, so 4 users are slower in total than 1 at 16k and 64k. One
  user's round is 110 rows, so 4 users are only 440 rows. That growth looks like attention cost
  growing faster than linearly with users, not like GEMM cost.
- **At 1k context, PTP's throughput tops out near 3k tok/s against AR's 28.7k.**
- **A single user is slow at long context too.** One PTP round at 64k takes 30.5 ms against 3.3 ms for an
  AR step, for 4.8 tokens against 1.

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
mask, the paged KV cache and its rollback by `num_rejected`, the per-request input layout (auxiliary
embedding, logical positions), vLLM's scheduler, the prefix split into full KV blocks past 4096 tokens, and CUDA graphs.

Not real:

- **The verify decode.** The real model reads its verify rows through the logit-Voronoi auxiliary
  decode (an iterative assignment over the top-128 logits, `k` rows per user per round). Here every row is
  a plain argmax over the vocabulary, so the decode's cost is missing from `ms/call`.
- **The acceptance test.** The relaxed nucleus test (a softmax over the verify rows) is not run either.
- **The auxiliary embedding.** The real scheme's embedding is a table lookup too. Here a random table stands in for it.
- **The tokens.** Every emitted token is an argmax of random logits. Only the counts mean anything.

## Layout

| file | role |
| --- | --- |
| `bench.py` | the benchmark |
| `plm_batch_bench/acceptance.py` | the tokens/call distribution, and the per-round draw |
| `plm_batch_bench/round.py` | per-request round state and the round layout |
| `plm_batch_bench/mask.py` | the batched round mask, one row of tables per request |
| `plm_batch_bench/batched.py` | what each request does in a step: round, first row, or prefill chunk |
| `plm_batch_bench/state.py` | per-step inputs: embeddings, positions, mask, attention metadata |
| `plm_batch_bench/sampler.py` | the round end in place of vLLM's rejection sampler |
| `plm_batch_bench/speculator.py` | hands vLLM each request's next drafts. No second forward |
| `plm_batch_bench/patches.py` | the vLLM patches: the V2 runner for a custom speculator, the request index in the mask, full prefix blocks |

The plugin patches vLLM internals, so vLLM is pinned to 0.26.0. `pyproject.toml` takes the `+cu129` release
wheel, which runs on CUDA 12 drivers, together with torch from the cu128 index (x86_64 and aarch64).
