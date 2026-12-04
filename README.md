# plm-batch-bench

A test bed for the efficiency of batched PLM (PTP) inference under vLLM. It keeps the bare minimum of the
`vllm_ptp` plugin: the fixed `k x k` round, the per-request round mask, many users per step on vLLM's
scheduler and paged KV cache. Every round computes what the real one computes, including the auxiliary
verify decode and the acceptance test. **Only the outcome is replaced: the number of accepted tokens is drawn
from a tokens/call distribution**, so throughput can be measured for any `k` and any acceptance profile
without a checkpoint. Weights are random (`load_format="dummy"`) and prompts are random token ids, so nothing is
downloaded. Real mode (`--dataset`) instead runs a PTP export's own weights on real prompts, each round with its own
outcome.

## Status

Setup for every number here: one GH200, the 1.3B model in fp16, the default histogram (4.83 tokens/call at `k = 10`),
and 128 tokens generated per user. AR is vLLM's plain autoregression on the same engine settings, with async scheduling.

- **At one user the per-call overhead is small.** At `k = 10` and 1k context a call costs 1.84 ms against AR's 1.52 ms
  (+22%), so one user gets 3.97x AR's tok/s. At `k = 4` the overhead is 4-17% at every context.
- **PLM beats AR in total tok/s everywhere except at short context with many users.** With the best `k` for each cell:
  - up to 16 users, at any context, PLM is 1.9-4.0x AR;
  - at 16k-64k context, for every user count the KV cache holds, it is 2.0-2.7x AR;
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
| 16k | k=7: 1894 (3.29x) | k=5: 4864 (2.96x) | k=5: 7061 (2.28x) | k=3: 8035 (2.10x) | – | – |
| 64k | k=5: 1315 (3.20x) | k=5: 2174 (2.85x) | k=5: 2530 (2.68x) | – | – | – |

A dash is a user count the KV cache cannot hold. The sweep covered `k` = 2-8, 10, 12 and 14. The raw rows of every run
are in `sweeps/gh200/`, one file per mode, `k` and context. The 16k and 64k rows here and in the AR table come from the
long-context grid below (`k` = 3, 4, 5, 7, 10 and AR, round 5, one GPU per mode and context).

### Measured: AR

| context \ users | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| tok/s 1k | 659 | 2526 | 9160 | 24538 | 39504 | 44864 |
| tok/s 4k | 634 | 2289 | 6581 | 11632 | 14081 | – |
| tok/s 16k | 576 | 1644 | 3096 | 3831 | – | – |
| tok/s 64k | 411 | 764 | 945 | – | – | – |
| ms/call 1k | 1.52 | 1.58 | 1.75 | 2.61 | 6.48 | 22.82 |
| ms/call 4k | 1.58 | 1.75 | 2.43 | 5.50 | 18.18 | – |
| ms/call 16k | 1.74 | 2.43 | 5.17 | 16.70 | – | – |
| ms/call 64k | 2.43 | 5.24 | 16.93 | – | – | – |

### Measured: capacity at long context

The KV cache, not `max_num_seqs`, bounds the batch at 16k and 64k. `--seqs-from-memory` caps `max_num_seqs` there, which
drops the graphs, buffers and cached temporaries sized for 1024 requests, and the KV cache gets the memory back (0.925 instead
of 0.9, both modes). Each pair below ran in one lease on one GPU, final plugin, at the most users the KV cache holds:

| cell | KV tokens | users | ms/call | tok/s | peak GiB |
|---|---|---|---|---|---|
| 16k, `k = 5`, before | 1,801,088 | 108 | 48.83 | 7631 | 91.8 |
| 16k, `k = 5`, after | 1,852,928 | 111 | 49.11 | 7797 | 90.7 |
| 64k, `k = 5`, before | 1,800,960 | 27 | 38.20 | 2438 | 91.8 |
| 64k, `k = 5`, after | 1,852,800 | 28 | 38.67 | 2498 | 90.0 |
| 16k, AR, before | 1,794,304 | 107 | 27.81 | 3848 | 88.0 |
| 16k, AR, after | 1,846,144 | 110 | 27.88 | 3945 | 89.9 |

Total tok/s is flat from about 64 users at 16k and 16 users at 64k on, for both modes, so the extra users add capacity
rather than throughput: the best tok/s at 16k is within 2% anywhere from 80 users to the maximum (`k = 5`: 7600-7800),
and at 64k `k = 5` gives 2450-2580 from 16 users on. The widest round, `k = 10` at 110 users and 16k, peaks 1.1 GiB short
of the device; at 0.94 it ran out of memory on its fp16 logits.

### Measured: 16k and 64k, every user count the KV cache holds

`scripts/cluster/grid` at `--generate 128` on the round-5 code, one GPU per mode and context (all on one node, raw rows in
`sweeps/gh200-long/`). The KV cache holds 111 PLM users at 16k (110 at `k = 10` and for AR) and 28 at 64k. Each cell
is ms/call with the overhead over AR's ms/call at the same user count. Modes run on different GPUs, which differ by a few
percent: the same-lease A/B puts `k = 5` at 64 users and 16k at +68% over AR (28.36 against 16.85 ms), the grid at +73%.

| 16k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 | max |
|---|---|---|---|---|---|---|---|---|---|
| `k = 3` | 1.86 (+7%) | 2.06 (+5%) | 2.54 (+4%) | 3.59 (+8%) | 5.74 (+11%) | 10.39 (+13%) | 19.67 (+18%) | 29.13 (+21%) | 33.13 (+19%) |
| `k = 4` | 1.91 (+10%) | 2.18 (+11%) | 2.76 (+13%) | 4.04 (+22%) | 7.15 (+38%) | 13.59 (+48%) | 25.96 (+55%) | 38.12 (+58%) | 43.29 (+55%) |
| `k = 5` | 1.92 (+10%) | 2.26 (+15%) | 2.84 (+17%) | 4.40 (+33%) | 7.82 (+51%) | 15.02 (+64%) | 28.84 (+73%) | 42.41 (+76%) | 48.47 (+74%) |
| `k = 7` | 2.19 (+26%) | 2.70 (+37%) | 4.06 (+67%) | 7.01 (+112%) | 13.35 (+158%) | 25.29 (+176%) | 49.41 (+196%) | 74.23 (+208%) | 85.13 (+205%) |
| `k = 10` | 2.69 (+55%) | 3.88 (+97%) | 6.39 (+163%) | 12.08 (+265%) | 23.49 (+355%) | 47.09 (+413%) | 92.70 (+455%) | 145.21 (+503%) | 159.68 (+473%) |
| AR | 1.74 | 1.97 | 2.43 | 3.31 | 5.17 | 9.17 | 16.70 | 24.07 | 27.87 |

| 64k | 1 | 2 | 4 | 8 | 16 | 20 | 24 | 28 (max) |
|---|---|---|---|---|---|---|---|---|
| `k = 3` | 2.53 (+4%) | 3.37 (+2%) | 5.16 (-2%) | 8.97 (-4%) | 16.31 (-4%) | 20.72 (-5%) | 24.36 (+0%) | 28.51 (+0%) |
| `k = 4` | 2.61 (+7%) | 3.63 (+9%) | 6.10 (+17%) | 11.17 (+20%) | 21.04 (+24%) | 26.68 (+23%) | 31.04 (+27%) | 36.24 (+27%) |
| `k = 5` | 2.62 (+8%) | 3.71 (+12%) | 6.35 (+21%) | 11.59 (+24%) | 21.82 (+29%) | 27.82 (+28%) | 32.08 (+32%) | 37.48 (+32%) |
| `k = 7` | 3.49 (+44%) | 5.68 (+71%) | 10.18 (+94%) | 19.45 (+108%) | 37.55 (+122%) | 47.05 (+117%) | 56.41 (+132%) | 65.27 (+129%) |
| `k = 10` | 5.32 (+119%) | 9.18 (+176%) | 17.22 (+229%) | 33.56 (+260%) | 66.26 (+291%) | 83.18 (+283%) | 100.02 (+311%) | 115.77 (+306%) |
| AR | 2.43 | 3.32 | 5.24 | 9.33 | 16.93 | 21.72 | 24.35 | 28.48 |

Total tok/s:

| 16k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 | max |
|---|---|---|---|---|---|---|---|---|---|
| `k = 3` | 1329 | 2394 | 3886 | 5508 | 6889 | 7603 | 8035 | 8138 | **8275** |
| `k = 4` | 1571 | 2756 | 4355 | 5958 | 6726 | 7079 | 7410 | 7569 | 7706 |
| `k = 5` | 1801 | 3048 | 4864 | 6275 | 7061 | 7351 | 7657 | 7809 | 7900 |
| `k = 7` | 1894 | 3065 | 4082 | 4728 | 4965 | 5240 | 5364 | 5356 | 5400 |
| `k = 10` | 1791 | 2484 | 3019 | 3194 | 3286 | 3279 | 3332 | 3190 | 3324 |
| AR | 576 | 1017 | 1644 | 2415 | 3096 | 3489 | 3831 | **3988** | 3947 |

| 64k | 1 | 2 | 4 | 8 | 16 | 20 | 24 | 28 (max) |
|---|---|---|---|---|---|---|---|---|
| `k = 3` | 976 | 1464 | 1916 | 2202 | 2423 | 2384 | 2433 | 2425 |
| `k = 4` | 1152 | 1657 | 1970 | 2152 | 2286 | 2253 | 2324 | 2322 |
| `k = 5` | 1315 | 1860 | 2174 | 2380 | 2530 | 2480 | **2581** | 2577 |
| `k = 7` | 1186 | 1458 | 1628 | 1704 | 1764 | 1760 | 1762 | 1776 |
| `k = 10` | 907 | 1052 | 1121 | 1150 | 1165 | 1160 | 1158 | 1167 |
| AR | 411 | 602 | 764 | 858 | 945 | 921 | **986** | 983 |

The best total tok/s is 8275 at 16k (`k = 3`, 111 users, 2.07x AR's best) and 2581 at 64k (`k = 5`, 24 users, 2.62x).
`k = 3` costs what AR does at 64k (its 48 packed rows fit FlashAttention 4's 64-row tile) and 4-21% more at 16k. AR no
longer dips at 64k with 20-24 users: `decode_splits.py` picks KV splits that fill the last SM wave (20 users 28.19 ->
21.72 ms in the grid), which made PLM's overhead there look smaller in round 4. The recommender below predates these
numbers: refit it before trusting its choice at 16k and 64k with many users.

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

### Measured: the 3B model

`--model models/plm-3b` (hidden 3072, 28 layers, 48 query and 12 KV heads, head dim 64: 86 KB of KV per token, 2.6x the
1.3B's). Acceptance is the 3B DPO checkpoint's GSM8K histogram under relaxed matching,
`histograms/plm-3b-dpo-gsm8k-relaxed-k10.json` (6.56 tokens/call at `k = 10`, 4.05 at `k = 5`; exact matching and
`k = 8, 16` are in `histograms/plm-3b-*`). The sweep ran `k` = 3, 5, 7, 10 and AR at 1k-64k (`sweeps/gh200-3b/`) on the
round-3 code, before the long-context work above, at the default 0.9 memory utilisation. Its cost-model fit is
`scripts/cost_model_gh200_3b.json`.

| context \ users | 1 | 4 | 8 | 16 | 32 | 128 | 512 |
|---|---|---|---|---|---|---|---|
| 1k | k=10: 2035 (5.46x) | k=7: 4901 (3.41x) | k=5: 7100 (2.66x) | k=3: 9341 (1.88x) | k=3: 11600 (1.33x) | k=3: 16229 (0.88x) | k=3: 17091 (0.74x) |
| 4k | k=10: 1748 (4.83x) | k=5: 4114 (3.40x) | k=5: 5646 (2.59x) | k=5: 6893 (2.00x) | k=3: 8185 (1.54x) | k=3: 9599 (1.26x) | – |
| 16k | k=7: 1403 (4.27x) | k=5: 2903 (3.83x) | k=5: 3633 (2.95x) | k=5: 4155 (2.67x) | k=5: 4517 (2.28x) | – | – |
| 64k | k=5: 900 (3.78x) | k=5: 1332 (4.18x) | k=5: 1516 (3.43x) | – | – | – | – |

Total tok/s with the best `k` (PLM / AR). `k = 5` costs +7% over AR's ms/call at one user at 16k and 64k, +37-78% at 8-32
users at 16k and +18% at 8 users at 64k. The KV cache holds 58 users at 16k and 14 at 64k; the sweep stopped at 32 and 8.
AR's 4-user cell at 64k (12.55 ms) is the wave dip `decode_splits.py` now removes, so the 4.18x there overstates PLM.
With its better acceptance the 3B gains more from PLM than the 1.3B wherever attention or the weight read dominates, and
it loses to AR at 1k context from 128 users, where the GEMMs are compute bound.

### Measured: real checkpoints on GSM8K (round 6)

Real mode (`--dataset`, see [Real mode](#real-mode) under Run) runs a PTP export with its own weights on real prompts,
and every round keeps its own outcome. Setup: the board's 1.3B (`ptp-gpt2-voronoi-1.3b-stride16-without-midtraining-dpo-tulu3`)
and 3B (`prakhar-dpo-ptp-3b-s16-lr5e-7-ep6-iter_0019980`) DPO exports, all 1319 GSM8K test prompts in the board's template
(101 tokens on average), answer budget 512, stop at end-of-text, fp16, relaxed = nucleus 0.94. All prompts are submitted at
once and `users` is how many run at a time. tok/s is every generated token over the timed pass's wall time, prefill and
tail included. AR is the same export as plain Llama, sampled as the board's AR run (t = 1, top-k 128). Raw files:
`/iopsstor/scratch/cscs/jcwill/plm-runs/r6-real/`. The measured tokens/call histograms (256 users) are
`histograms/real-gh200-{1.3b,3b}-dpo-gsm8k-*`; the board's own for the same checkpoints are `histograms/plm-{1.3b,3b}-dpo-gsm8k-*`.

Total tok/s in two leases (lease 1 / lease 2 where both ran it). PLM runs in fp16, as on the board. AR runs fp16 sampled
in both leases, bf16 sampled (the board's AR dtype) in lease 1 and fp16 greedy in lease 2:

| model | mode | 64 users | 256 users | 1319 users |
|---|---|---|---|---|
| 1.3B | AR fp16 sampled | 18679 / 20756 | 32573 / 35090 | 39170 / 41392 |
| 1.3B | AR bf16 sampled | 19653 / – | 33044 / – | 39222 / – |
| 1.3B | AR fp16 greedy | – / 19579 | – / 30568 | – / 35783 |
| 1.3B | `k = 3` | 23141 / 23406 | 31119 / 31403 | 36596 / 36950 |
| 1.3B | `k = 5` | 18910 / – | 21462 / – | 22896 / – |
| 1.3B | `k = 10` | 9214 / 9323 | 9809 / 9871 | 9810 / 9876 |
| 1.3B | `k = 10` exact | 7285 / – | 7716 / – | 7731 / – |
| 3B | AR fp16 sampled | 13348 / 13472 | 22525 / 22895 | 26675 / 27779 |
| 3B | AR bf16 sampled | 14476 / – | 23433 / – | 30553 / – |
| 3B | AR fp16 greedy | – / 14168 | – / 23317 | – / 30972 |
| 3B | `k = 3` | 13018 / 13077 | 15268 / 15416 | 16872 / 17374 |
| 3B | `k = 5` | 9343 / – | 10352 / – | 10840 / – |
| 3B | `k = 7` | 6672 / 6764 | 7289 / 7419 | 7458 / 7586 |
| 3B | `k = 10` | 4527 / – | 4727 / – | 4727 / – |
| 3B | `k = 10` exact | 3647 / – | 3809 / – | 3817 / – |

`k = 3` over each AR baseline of the same lease:

| model | users | over AR fp16 sampled (lease 1 / 2) | over AR bf16 sampled (lease 1) | over AR fp16 greedy (lease 2) |
|---|---|---|---|---|
| 1.3B | 64 | 1.24x / 1.13x | 1.18x | 1.20x |
| 1.3B | 256 | 0.96x / 0.89x | 0.94x | 1.03x |
| 1.3B | 1319 | 0.93x / 0.89x | 0.93x | 1.03x |
| 3B | 64 | 0.98x / 0.97x | 0.90x | 0.92x |
| 3B | 256 | 0.68x / 0.67x | 0.65x | 0.66x |
| 3B | 1319 | 0.63x / 0.63x | 0.55x | 0.56x |

fp16 sampled is the slowest AR for the 3B: at 1319 users bf16 sampled is 15% faster (24.7 against 28.4 ms a step, lease
1) and fp16 greedy 11% faster (24.1 against 27.4 ms, lease 2). For the 1.3B bf16 sampled is 0-5% faster than fp16
sampled, and fp16 greedy is 6-14% slower (35.8k against 41.4k tok/s at 1319 users, lease 2). Above `k = 3` only the
1.3B's `k = 5` at 64 users comes near AR: 1.01x fp16 sampled, 0.96x bf16 sampled. At `k = 10` a step holds at most 149
rounds (the 16384-token budget), so 256 and 1319 users run the same steps.

Validation against the board, which ran the production decoder (`ptp_generate.py`) one request at a time; accuracy is
the board's scorer:

| run | accuracy, 256 users | board | tokens/call | board, first call kept (dropped) |
|---|---|---|---|---|
| 1.3B `k = 10` relaxed | 26.8% | 29.4%; 27.0-29.7% over the board's own `k` = 2-16 | 5.86 | 5.68 (5.78) |
| 1.3B `k = 10` exact | 28.3% | 28.1% (`k` = 7 and 10) | 4.53 | 4.47 (4.52), 835 prompts |
| 1.3B `k = 5` / `k = 3` relaxed | 27.8% / 29.3% | 29.0% (`k = 4`) / 28.4% (`k = 2`) | 4.01 / 2.72 | |
| 1.3B AR bf16 / fp16 sampled | 25.8-27.8% / 26.4-27.5% | 27.7% (bf16) | | |
| 1.3B AR fp16 greedy | 31.6-32.0% | – | | |
| 3B `k = 7` relaxed | 38.0% | 37.4% | 5.37 | 5.40 (5.40), 948 prompts |
| 3B `k = 10` relaxed | 40.3% | 37.3%; 37.3-38.4% over `k` = 2-16 | 6.55 | 6.56 (6.62) |
| 3B `k = 10` exact | 38.3% | 37.2% (`k = 7`), 37.7% (`k = 10`) | 5.21 | 5.21 (5.25), 861 prompts |
| 3B AR bf16 / fp16 sampled | 36.2-37.7% / 36.4-38.8% | 39.0% (bf16) | | |
| 3B AR fp16 greedy | 39.0-39.2% | – | | |

AR ranges are over the three user counts: vLLM's per-request seeds differ from the board's run, so sampled AR is another
sample. Sampled AR is the like-for-like baseline, as on the board; greedy AR, which the board did not run, is listed for
information. The board's tokens/call covers the prompts whose per-call record is complete
(the count given where it is not all 1319); the bench's covers all 1319.

- **Exact match reproduces the board's generations.** 1055 of the 1.3B's 1319 continuations are token for token the
  production decoder's at every user count, and 1075 of the 3B's at 256 and 1319 users; the rest part at a near-tie
  argmax. Exact output depends on `k` only through such fp16 near-ties: the board's own exact runs at `k = 7` and `k = 10`
  agree on all 1319 continuations for the 1.3B but on 1124 for the 3B, and the bench's 3B at 64 users matches 1073 of
  the board's `k = 7` ones and 1085 of its `k = 10` ones.
- **Production's first call differs by model.** It runs on a chain the prefill drafted, where the bench runs a one-row
  round that it does not count. For the 1.3B it accepts 0.34 (exact) / 0.38 (relaxed) tokens on average at `k = 10`, and
  the tokens/call match once it is dropped: on the 667 identical exact continuations with a complete board record, 4.61
  against the board's 4.56 kept and 4.62 dropped. For the 3B it accepts 2.05 (exact) / 2.55 (relaxed) at `k = 10` and
  4.66 at relaxed `k = 7`, and the bench matches the board with it kept: on the 710 identical exact continuations, 5.32
  against the board's 5.31 kept and 5.36 dropped.
- **Relaxed output depends on where rounds start.** An accepted chain token is a hypothesis argmax, not what the verify
  decode would have drawn. The bench's rounds start one position later than production's, so its relaxed generations
  part from the board's after a median of 14 (3B) to 17 (1.3B) tokens at `k = 10` and are another sample; the board's
  own relaxed accuracy moves over a similar range with `k` alone.
- **Generations reproduce at the same user count, not across user counts.** At the same count the second lease gives
  the same 1319 generations (1.3B `k = 3` and `k = 10`, 3B `k = 3` and `k = 7`, 1.3B sampled AR; the 3B's sampled AR
  only 1160-1177), and the eager teacher-recording runs (1.3B `k = 5` and `k = 10`, 256 users) match the 256-user runs
  on all 1319. Another user count changes the batch shapes, so fp16 near-ties flip; identical continuations of 1319:

| run | 1.3B, 64 vs 256 / 256 vs 1319 users | 3B, 64 vs 256 / 256 vs 1319 users |
|---|---|---|
| `k = 3` relaxed | 1089 / 1304 | 1096 / 1309 |
| `k = 5` relaxed | 1301 / 1307 | 1300 / 1310 |
| `k = 7` relaxed | – | 1306 / 1318 |
| `k = 10` relaxed | 1209 / 1319 | 1202 / 1319 |
| `k = 10` exact | 1202 / 1319 | 1195 / 1319 |
| AR fp16 greedy | 1154 / 1187 | 1185 / 1189 |
| AR fp16, bf16 sampled | 0 / 0 | 0 / 0 |

Real against synthetic: the synthetic bench at prompt 100 (the GSM8K prompts' mean) and generate 264, drawing from the
measured histogram, overestimates real e2e tok/s the more, the cheaper a step is. 264 is the board's 1.3B mean answer,
not these runs': they average 271-276 generated tokens (1.3B PLM), 284-289 (1.3B AR) and 312-319 (3B), so the 3B's
synthetic runs generate 15-17% fewer tokens than its real ones. The synthetic runs are from lease 2 and the real ones from lease 1; lease 2's real AR was faster for the 1.3B, so
with same-lease real numbers the AR rows read -31% / -44% (1.3B) and -21% / -31% (3B), and the PLM rows move by at
most a point. Real traffic adds the same fixed costs to every
step: requests of a few to 512 tokens finish and arrive all the time, prefill shares the steps, and the tail runs with
few users.

| model, mode | synthetic, 64 / 256 users | real, 64 / 256 users | real vs synthetic |
|---|---|---|---|
| 1.3B, `k = 3` | 32.6k / 38.2k | 23.1k / 31.1k | -29% / -19% |
| 1.3B, `k = 5` | 22.5k / 25.0k | 18.9k / 21.5k | -16% / -14% |
| 1.3B, `k = 10` | 10.0k / 10.6k | 9.2k / 9.8k | -8% / -7% |
| 1.3B, AR | 30.0k / 62.3k | 18.7k / 32.6k | -38% / -48% |
| 3B, `k = 3` | 15.7k / 18.4k | 13.0k / 15.3k | -17% / -17% |
| 3B, `k = 5` | 10.8k / 11.7k | 9.3k / 10.4k | -14% / -12% |
| 3B, `k = 7` | 7.7k / 8.1k | 6.7k / 7.3k | -13% / -11% |
| 3B, `k = 10` | 5.1k / 5.2k | 4.5k / 4.7k | -11% / -9% |
| 3B, AR | 17.1k / 33.1k | 13.3k / 22.5k | -22% / -32% |

Real numbers are the first lease's, AR fp16 sampled. AR loses the most, so PLM's ratio to AR on real traffic is better
than the synthetic sweep's, though sampled AR still wins from 256 users for the 1.3B and every AR from 64 for the 3B.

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
  - The confirmed prefix needs no mask, so it runs on paged FlashAttention: FA3, or FA4 (`fa4_prefix.py`) with KV
    splits that fill the GPU's last wave. FA4's tile is picked by the round's packed GQA rows: 64 rows up to `k = 3`, else
    128 or 192, whichever pads less. At few rows FA4 launches with PDL.
  - From a full wave of CTAs on, at long context, FA4's KV split count minimises a cost model of SM waves at the power
    cap (k=7 at 64k, 20 users: 51.3 -> 48.1 ms/call). Its split-KV combine runs as one batch of rows: vLLM's varlen combine
    launched a grid quadratic in the requests. AR's FlashAttention 3 decode gets the same wave treatment
    (`decode_splits.py`): 20 users at 64k 27.0 -> 22.0 ms/call.
  - FA4's softmax keeps each row's offset fixed after the first KV block instead of tracking the running maximum
    (`fa4_offset.py`): no per-block maximum and no output rescale. A block whose exponentials would exceed 2^14 is
    redone with the usual online softmax. `k = 5`, same lease, two interleaved rounds: 64 users at 16k 29.46 -> 29.10
    ms/call (AR 17.07), 16 users at 64k 22.24 -> 21.90 (AR 16.76). `PTP_PREFIX_SOFTMAX=max` runs FA4's own softmax.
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
- **Long context with many requests** (`nano_batch.py`): from 64 requests and 1024 rows at a `max_model_len` of 8192
  or more, a FULL-graph step runs as two halves on two CUDA streams, so one half's GEMMs overlap the other's attention.
  The GPU runs at its power cap there, so the gain is 1-3% (16k, `k = 3` at 111 users: 33.49 -> 32.72 ms).
- **Round end at few rows**: the verify rows' vocabulary passes (shortlist scan, nucleus statistics) split each row
  over several programs when a step has fewer rows than half the SMs.
- **Capacity at long context** (`bench.py`): `max_num_seqs` is capped at the users the memory budget could hold as KV,
  and the round graphs with it; the memory this frees goes to the KV cache (0.925 from 8k context, both modes).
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
  - PDL through FA4's split-KV combine (with FA4 signalling its dependents early it cost 2% at one user and 64k);
  - the fused attention for `k = 4` at 820 short requests, which is bound by its prefix KV reads.
- **Memory.** vLLM's memory profiling does not account for the CUDA graphs or the step's logits, so at short context the
  engine ends up near 95 of 95 GiB against its 85.5 GiB target. At long context the cap on `max_num_seqs` frees 3.6 GiB
  (16k, k=5, 108 users: 91.8 -> 88.2 GiB), most of which goes back to the KV cache (0.925). The logits of a step are fp16
  for every row: k=10 at 112 users and 16k is 1.14 GiB, which ran out of memory at 0.94.
- **The long-context prefix of a 128-row round tile is power bound, not schedule bound.** At `k = 5` (120 packed rows,
  head dim 64) FA4 reads the KV at ~2.5 TB/s sustained against AR's ~3.1, and every 32 KB KV block costs ~2050 SM cycles
  (tensor ~1024 + MUFU ~1024, not overlapped). Shortening the chain does not pay: issuing each block's QK GEMM one block
  ahead (two score accumulators, 3 KV stages) ran at the same 849-851 us a layer as the plain loop (64 users at 16k), and
  replacing every exponential by one FFMA (a timing probe with wrong results) cut the cycles by ~22% but dropped the SM
  clock from 1200 to 960-1005 MHz at the same ~550 W, for 6% less time (820-835 against 873 us). The energy per KV byte
  of 120 rows of fp16 tensor work (211-224 pJ against AR's ~178) sets the rate; a faster prefix needs less energy per
  byte, e.g. fewer padded or redundant rows, not more overlap.
- **An fp8 (e4m3) KV cache helps AR more than PLM, so it is not adopted** (round 6, same-lease A/Bs and a 16k/64k grid).
  - **Capacity doubles in both modes:** 16k goes from 111 to 222 users, 64k from 28 to 56.
  - **AR gains most:** 19-31% less ms/call from 16 users on, and +46-53% best total tok/s.
  - **PLM gains only at `k = 3`:** 14-24% less ms/call and +32-33% best tok/s.
  - **`k >= 4` gains nothing per call.** vLLM 0.26's FA4 has no fp8 path on SM90, and FA3's fp8 forward uses a 192-row tile,
    so `k = 5`'s prefix takes 769 µs a layer against 742 on fp16 FA4. Over AR, `k = 5` at 16k and 64 users goes from +64%
    to +140%.
  - **PLM's lead at the best tok/s shrinks:** 2.07x to 1.90x at 16k and 2.62x to 2.30x at 64k.
  - **What would change it:** an fp8 FA4 SM90 prefix with 128-row tiles, estimated ~25% under fp16 FA4. That would only hold
    PLM's lead, not widen it.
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
| `--users` | the batch sizes to measure; `max` is as many as the KV cache holds. Any above that are skipped |
| `--prompt-length`, `--generate` | the context per user, and the tokens generated per user (default 128) |
| `--token-budget` | `max_num_batched_tokens` (default 16384), rounded up to whole rounds (16390, 149 rounds, at `k = 10`), capped at whole rounds of `max_num_seqs * max_model_len` |
| `--match` | the acceptance test each round computes before the draw replaces its outcome: `relaxed` (nucleus 0.94, default) or `exact` |
| `--async-scheduling` | vLLM's async scheduling, default on; `--no-async-scheduling` for the synchronous engine |
| `--round-graphs` | PTP: capture FULL CUDA graphs for every whole number of rounds up to the token budget, not only vLLM's sizes up to 512 tokens (default on). About 2 GiB of graph memory |
| `--block-size` | KV block size: 128 when `max_model_len` is 2048 or more, else 64 |
| `--seqs-from-memory` | cap `max_num_seqs` (and the round graphs) at the users the memory budget could hold as KV (default on; 16k: 115 instead of 1024) |
| `--gpu-memory-utilization` | 0.9, and 0.925 from a `max_model_len` of 8192 when `--seqs-from-memory` is on (both modes alike) |
| `--dataset`, `--prompt-count`, `--generations`, `--histogram-out`, `--ar-temperature`, `--ar-top-k` | real mode ([below](#real-mode)) |

Environment switches, for checks and A/Bs (every default is the fast path):

| variable | meaning |
| --- | --- |
| `PTP_ATTENTION` | `split` (default), `flex` (FlexAttention under the round mask, the original path), or `check` (eager only) |
| `PTP_PREFIX_KERNEL` | the prefix half's kernel: `auto` (default), `fa3`, `fa4`, or `fused` (`paged_round_attention` for both halves at any context) |
| `PTP_PREFIX_SOFTMAX` | FA4 prefix softmax: `offset` (default, `fa4_offset.py`: a fixed per-row offset after the first KV block) or `max` (FlashAttention 4's own online softmax) |
| `PLM_ROUND_END_GRAPHS` | `0` runs the same round-end kernels eagerly |
| `PLM_FUSED_SWIGLU` | `0` keeps vLLM's MLP |
| `PLM_SMALL_GEMM` | `0` keeps cuBLAS for every projection |
| `PLM_PDL` | `0` turns programmatic dependent launch off |
| `PLM_SPLIT_SCAN`, `PLM_SPLIT_NUCLEUS` | `0` reads each verify row's vocabulary with one program in the round end's scan and nucleus statistics, also at a few rows |
| `PLM_DECODE_SPLITS` | `0` keeps vLLM's own KV split count for AR's FlashAttention 3 decode (default: the fewest splits of at least 4096 keys that fill the last SM wave to 90%: it changes 20-28 users at 64k and 24-40 at 16k) |
| `PLM_NANO_BATCH` | `0` keeps one batch per step; `force` splits every FULL-graph step of two or more requests into two nano-batches on two streams (default: 64 or more requests and 1024 or more rows at a `max_model_len` of 8192 or more) |
| `PLM_TEACHER` | `record:PATH` or `replay:PATH`, the lockstep teacher (set by `parity.py --teacher`) |
| `PLM_REAL_OUTCOME` | `1` keeps each round's own outcome instead of the draw (set by `--dataset`) |

### Real mode

```bash
uv run python bench.py --k 10 --model <PTP export> --dataset gsm8k/prompts.json --generate 512 --users 64 256 max \
                       --generations runs/plm-k10.json --histogram-out runs/plm-k10-histogram.json --out runs/plm-k10-bench.json
uv run python bench.py --ar --model <PTP export> --dataset gsm8k/prompts.json --generate 512 --users 64 256 max --generations runs/ar.json
scripts/real_gsm8k.sh EXPORT TAG OUT_DIR k10-relaxed k3-relaxed ar     # one engine per spec (the specs are listed in its header)
```

| flag | meaning |
| --- | --- |
| `--dataset` | a JSON list of prompt strings; switches real mode on (without it nothing changes) |
| `--prompt-count` | the first N prompts (default all) |
| `--generate` | the answer budget; every request also stops at end-of-text |
| `--users` | how many requests run at a time, at most `--max-num-seqs`; all prompts are submitted at once, and `max` is all of them |
| `--generations` | the timed pass's generations in `ptp_generate.py`'s results format, one file per user count (`-u<users>`), for the board's `lmeval_suite/score.py` |
| `--histogram-out` | PTP: the measured tokens/call histogram, one file per user count |
| `--ar-temperature`, `--ar-top-k` | AR's sampling (default 1 and 128, the board's AR) |

The export's weights are loaded (`load_format="auto"`), and prompts are tokenized as `ptp_generate.py` does. Each round's
`num_correct` is the model's own (`PLM_REAL_OUTCOME=1`, set by bench.py). AR runs the export as plain Llama
(`PTPBackboneForCausalLM`). `max_model_len` is sized for the longest prompt, and the users the KV cache holds at that
length are not a cap, since most requests are far shorter; preemptions are reported. Each user count runs every prompt twice, and the prefix cache is cleared before the timed pass. The prefill's
token and the one-row first round are not calls. `ms/call` is the mean of every step, and both tok/s columns are e2e.
With `PLM_TEACHER=record:PATH` the teacher also records each round's acceptance; a replay reports `accept_agreement` and
the tokens/call its own acceptance would give on the reference's inputs (`own_tokens_per_call`), and refuses a reference
recorded without acceptance (one made before real mode).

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

Real mode (`--dataset`) makes all three real: a PTP export's weights, real prompts, and each round's own outcome.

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
| `real.py`, `scripts/real_gsm8k.sh` | bench.py's real mode (a PTP export on real prompts, each round's own outcome), and its GSM8K runs |
| `parity.py` | the correctness gate: token parity against a reference, or lockstep teacher replay |
| `plm_batch_bench/acceptance.py` | the tokens/call distribution, and the per-round draw |
| `plm_batch_bench/round.py`, `batched.py`, `state.py` | round state per request slot, what each request does in a step, the step's inputs and attention metadata |
| `plm_batch_bench/round_inputs.py`, `round_inputs_kernels.py`, `pinned_staging.py` | the round inputs built on the device, persistent host staging |
| `plm_batch_bench/mask.py` | the batched round mask (the FlexAttention path and the round kernels' tables) |
| `plm_batch_bench/split_attention.py`, `fa4_prefix.py`, `fa4_offset.py`, `round_attention.py`, `paged_round_attention.py`, `attention_check.py` | the split attention, FA4's prefix call (with PDL and the one-batch combine), its max-free softmax, the round-key kernel, the fused short-context kernel, and the check mode |
| `plm_batch_bench/sampler.py`, `round_end.py`, `round_kernels.py`, `exact_topk.py` | the round end (verify decode, acceptance test, argmax, then the draw), its CUDA graphs and kernels |
| `plm_batch_bench/auxiliary_ptp.py`, `iterate_assignment_ptp.py`, `iterate_fast_ptp.py`, `iterate_fused_ptp.py` | the checkpoint's auxiliary scheme and its iterate decode engines |
| `plm_batch_bench/model.py`, `rope_kv.py`, `small_gemm.py`, `pdl.py`, `fused_swiglu.py` | the PTP model and its fused forward kernels |
| `plm_batch_bench/nano_batch.py` | a long-context step of many requests as two nano-batches on two streams |
| `plm_batch_bench/speculator.py` | hands vLLM each request's next drafts. No second forward |
| `plm_batch_bench/decode_splits.py` | AR's FlashAttention 3 decode: KV splits that fill the SM waves |
| `plm_batch_bench/patches.py` | the vLLM patches: the V2 runner for a custom speculator, async scheduling with device drafts, graph sizes |
| `plm_batch_bench/teacher.py`, `parity_weights.py` | the lockstep teacher, and the seeded weights for `parity.py` |
| `scripts/cost_model.py`, `cost_model_gh200.json`, `recommend_k.py` | the step-time model, its GH200 fit, and the `k` recommender |
| `scripts/profile_cell.py`, `host_profile.py` | the torch profiler over one cell; host time per step |
| `scripts/prefix_roofline.py` | the prefix attention's KV TB/s and TFLOP/s per kernel configuration, beside the KV-read floor and AR's decode |
| `scripts/check_offset_softmax.py`, `check_add_rms_norm.py`, `check_rope_kv.py` | fp32 component checks of the max-free prefix softmax, the fused add + RMSNorm and the RoPE + KV write |
| `scripts/diag/` | measurement tools for the power-capped GPU (round 5): `kernel_driver.py sustain` (CUDA-graph replays per kernel config with NVML clock, power and pJ per KV byte), ncu/nsys wrappers, SASS stall tables, the FA4 clock64 timeline and schedule variants, and the round-5 gate and A/B scripts. Nsight Compute/Systems live in `/iopsstor/scratch/cscs/jcwill/tools` (see its README) |
| `scripts/overlap_probe.py`, `gemm_tiles.py` | attention beside GEMMs on two streams, and GEMM tiles at 480-2880 rows with their energy, outside the engine |
| `scripts/table.py`, `latex_table.py` | markdown tables and the table image from a directory of bench JSON |
| `scripts/cluster/` | for CSCS clariden. `cssh`, `sync`: ssh and rsync through the jump host. `launch`: one command on an exclusively leased GH200 of a holder job. `abab`: an interleaved A/B on one GPU. `grid`: the context x users grid, one GPU per context |
| `histograms/` | tokens/call histograms: `plm-1.3b-sft-*` (the default), the board's GSM8K runs of the 1.3B and 3B DPO checkpoints (`plm-{1.3b,3b}-dpo-gsm8k-*`), and real mode's on GH200 (`real-gh200-*`) |
| `sweeps/gh200/` | the final `k` sweep and AR, one JSON per mode, `k` and context |
| `baseline/gh200/` | the starting point's tables (synchronous scheduling, FlexAttention) |

The plugin patches vLLM internals, so vLLM is pinned to 0.26.0. `pyproject.toml` takes the `+cu129` release wheel,
which runs on CUDA 12 drivers, with torch from the cu128 index (x86_64 and aarch64). quack and the CuTe FA4 kernels
come with vLLM.
