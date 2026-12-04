"""bench.py's real mode: a PTP export's weights, a benchmark's prompts, and each round's own outcome.

    python bench.py --model <export> --dataset gsm8k/prompts.json --generate 512 --k 10 --users 64 256 max \\
                    --generations runs/plm-k10.json --histogram-out runs/plm-k10-histogram.json
    python bench.py --ar --model <export> --dataset gsm8k/prompts.json --generate 512 --users 64 256 max --generations runs/ar.json

Prompts are tokenized as ``ptp_generate.py`` does (the export's tokenizer, no special tokens added) and every request
stops at the end-of-text token or the budget. All of them are submitted at once; ``--users`` is how many run at a time
(vLLM's scheduler admits the next one as one finishes). Each user count runs every prompt twice: a warm pass, then,
after the prefix cache is cleared, the timed pass, whose generations are written in ``ptp_generate.py``'s results format
for the board's scorer. tok/s is every generated token over the timed pass's wall time, prefill included.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast
    from vllm import LLM, RequestOutput, SamplingParams

    from bench import Step, StepTimer

FIRST_EMISSIONS = 2     # the prefill's token and the one-row first round's: neither is a call, as in ptp_generate.py's per-call record
PREEMPTIONS = "vllm:num_preemptions"


@dataclass
class Dataset:
    texts: list[str]
    token_ids: list[list[int]]
    eos_token_id: int
    tokenizer: PreTrainedTokenizerFast


def load_dataset(path: Path, count: int | None, model: Path) -> Dataset:
    # The fast tokenizer straight from tokenizer.json: AutoTokenizer would first load the export's remote-code config.
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model))
    texts = json.loads(path.read_text())[:count]
    return Dataset(texts, [tokenizer(text).input_ids for text in texts], int(tokenizer.eos_token_id), tokenizer)


def configure(args: argparse.Namespace) -> Dataset:
    """The engine is sized for the longest prompt; every prompt can be in flight at once, so the KV cache, not a cap, bounds the batch."""
    dataset = load_dataset(args.dataset, args.prompt_count, args.model)
    args.prompt_length = max(map(len, dataset.token_ids))
    args.max_num_seqs = args.max_num_seqs or len(dataset.texts)
    args.seqs_from_memory = False
    return dataset


def sampling_params(args: argparse.Namespace, dataset: Dataset) -> SamplingParams:
    """PTP decides its tokens in the round end, so its sampler settings are unused. AR samples as the board's AR run does."""
    from vllm import SamplingParams

    temperature, top_k = (args.ar_temperature, args.ar_top_k) if args.ar else (0.0, -1)
    return SamplingParams(max_tokens=args.generate, stop_token_ids=[dataset.eos_token_id], temperature=temperature, top_k=top_k, detokenize=False)


class EmissionLog:
    """Tokens each request emitted in each step, before the scheduler cuts them at the end-of-text token or the budget: a round's own tokens/call.

    It wraps the in-process scheduler's ``update_from_output``, a vLLM internal (as ``bench.StepTimer`` does). Upstream-shaped, vLLM would
    report each request's accepted tokens per step in its ``RequestOutput``, as its spec-decode metrics do in aggregate.
    """

    def __init__(self, llm: LLM) -> None:
        self.scheduler = llm.llm_engine.engine_core.engine_core.scheduler
        self.counts: dict[str, list[int]] = {}
        update_from_output = self.scheduler.update_from_output

        def logging_update_from_output(scheduler_output, model_runner_output, *args, **kwargs):
            self._log(scheduler_output, model_runner_output)
            return update_from_output(scheduler_output, model_runner_output, *args, **kwargs)

        self.scheduler.update_from_output = logging_update_from_output

    def _log(self, scheduler_output, model_runner_output) -> None:
        sampled = model_runner_output.sampled_token_ids
        if not sampled:
            return
        for request_id in scheduler_output.num_scheduled_tokens:
            request = self.scheduler.requests.get(request_id)
            if request is None or request.is_finished():
                continue
            count = len(sampled[model_runner_output.req_id_to_index[request_id]])
            if count:
                self.counts.setdefault(external_request_id(request_id), []).append(count)


def external_request_id(internal_id: str) -> str:
    """vLLM appends ``-<8 random characters>`` to the id ``LLM.generate`` gave the request."""
    return internal_id.rsplit("-", 1)[0]


def set_concurrency(llm: LLM, users: int) -> int:
    """At most ``users`` requests run at once, and never more than max_num_seqs, which graphs and buffers are sized for; the rest wait in the
    scheduler's queue. Returns the users that run.

    It sets a vLLM scheduler internal, so that every user count shares one engine and its compiled graphs. Upstream-shaped, the engine
    would take a runtime limit on its running requests.
    """
    users = min(users, llm.llm_engine.vllm_config.scheduler_config.max_num_seqs)
    llm.llm_engine.engine_core.engine_core.scheduler.max_num_running_reqs = users
    return users


def clipped(calls: list[int], tokens_after_first: int) -> list[int]:
    """The calls a request needed for its kept tokens, the last one cut at the end-of-text token or the budget."""
    kept, total = [], 0
    for count in calls:
        if total >= tokens_after_first:
            break
        kept.append(min(count, tokens_after_first - total))
        total += kept[-1]
    return kept


def generation_record(output: RequestOutput, text: str, tokenizer: PreTrainedTokenizerFast, log: EmissionLog | None, ar: bool) -> dict:
    """In the board's format: its PTP continuations keep the end-of-text token, its AR ones (vLLM's detokenizer) do not. tokens_per_call is
    ptp_generate.py's steady tokens over steady rounds: every token the calls emitted, the last call's past the end-of-text token too."""
    token_ids = list(output.outputs[0].token_ids)
    calls = log.counts.get(output.request_id, [])[FIRST_EMISSIONS:] if log is not None else [1] * len(token_ids)
    return {"prompt": text, "continuation": tokenizer.decode(token_ids, skip_special_tokens=ar), "accepted_per_call": [count - 1 for count in calls],
            "calls": len(calls), "tokens": len(token_ids), "ms": 1000 * (output.metrics.last_token_ts - output.metrics.scheduled_ts),
            "tokens_per_call": sum(calls) / len(calls) if calls else 0.0}


def histogram(records: list[dict], clip: bool) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        calls = [accepted + 1 for accepted in record["accepted_per_call"]]
        for count in clipped(calls, record["tokens"] - FIRST_EMISSIONS) if clip else calls:
            counts[str(count)] = counts.get(str(count), 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


def mean_tokens_per_call(counts: dict[str, int]) -> float:
    calls = sum(counts.values())
    return sum(int(tokens) * number for tokens, number in counts.items()) / calls if calls else 0.0


def first_emission_anomalies(log: EmissionLog) -> int:
    """Requests whose first two emissions are not one token each: a preempted request restarts its chain and breaks the call count."""
    return sum(counts[:FIRST_EMISSIONS] != [1] * FIRST_EMISSIONS for counts in log.counts.values())


def step_rates(steps: list[Step], width: int) -> dict:
    """Every step of the timed pass: requests finish and arrive throughout, so nearly no step is steady in bench.py's sense.
    Steps no request arrives in are also given apart, since they carry no prefill."""
    if not steps:
        return {"ms_per_call": 0.0, "median_ms_per_call": 0.0, "rounds_per_call": 0.0, "full_rounds_per_call": 0.0, "steady_steps": 0, "arrival_free_ms_per_call": 0.0}
    seconds = sorted(step[0] for step in steps)
    arrival_free = [step[0] for step in steps if step[2] == 0]
    full_rounds = sum(count == width for step in steps for count in step[1].values())
    return {"ms_per_call": 1000 * sum(seconds) / len(seconds), "median_ms_per_call": 1000 * seconds[len(seconds) // 2],
            "rounds_per_call": sum(len(step[1]) for step in steps) / len(steps), "full_rounds_per_call": full_rounds / len(steps),
            "steady_steps": len(arrival_free), "arrival_free_ms_per_call": 1000 * sum(arrival_free) / len(arrival_free) if arrival_free else 0.0}


def timed_pass(llm: LLM, timer: StepTimer, log: EmissionLog | None, prompts: list[dict], params: SamplingParams) -> tuple[list[RequestOutput], float]:
    timer.steps.clear()
    if log is not None:
        log.counts.clear()
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return outputs, time.perf_counter() - started


def measure(llm: LLM, timer: StepTimer, log: EmissionLog | None, users: int, dataset: Dataset, args: argparse.Namespace, width: int) -> tuple[dict, list[dict]]:
    prompts = [{"prompt_token_ids": token_ids} for token_ids in dataset.token_ids]
    params = sampling_params(args, dataset)
    users = set_concurrency(llm, users)
    llm.generate(prompts, params, use_tqdm=False)
    # The warm pass cached every prompt: left in place, the timed pass's prefill would cost nothing.
    if not llm.reset_prefix_cache():
        raise RuntimeError("could not reset the prefix cache: the timed pass would reuse the warm pass's prefill")
    preemptions_before = metric(llm, PREEMPTIONS)
    outputs, seconds = timed_pass(llm, timer, log, prompts, params)
    records = [generation_record(output, text, dataset.tokenizer, log, args.ar) for output, text in zip(outputs, dataset.texts)]
    return summary_row(llm, timer, log, users, width, outputs, records, seconds, preemptions_before), records


def summary_row(llm: LLM, timer: StepTimer, log: EmissionLog | None, users: int, width: int, outputs: list[RequestOutput], records: list[dict], seconds: float,
                preemptions_before: float) -> dict:
    tokens = sum(record["tokens"] for record in records)
    rates = step_rates(timer.steps, width)
    # Every token counts here, so both of bench.py's tok/s columns are the end-to-end rate.
    return {"users": users, **rates, "tokens_per_second": tokens / seconds, "e2e_tokens_per_second": tokens / seconds, "seconds": seconds, "tokens": tokens,
            "measured_tokens_per_call": mean_tokens_per_call(histogram(records, clip=False)), "clipped_tokens_per_call": mean_tokens_per_call(histogram(records, clip=True)),
            "mean_ttft_ms": 1000 * sum(output.metrics.first_token_latency for output in outputs) / len(outputs), "steps": len(timer.steps),
            "preemptions": int(metric(llm, PREEMPTIONS) - preemptions_before), "first_emission_anomalies": first_emission_anomalies(log) if log else 0,
            "ms_between_user_rounds": rates["ms_per_call"] * users / rates["rounds_per_call"] if rates["rounds_per_call"] else 0.0}


def metric(llm: LLM, name: str) -> float:
    return sum(sample.value for sample in llm.get_metrics() if sample.name == name)


def per_users_path(path: Path, users: int) -> Path:
    return path.with_name(f"{path.stem}-u{users}{path.suffix}")


def generation_config(args: argparse.Namespace, users: int) -> dict:
    return {"bench": "plm-batch-bench real mode", "mode": "ar" if args.ar else "ptp", "k": None if args.ar else args.k, "match": None if args.ar else args.match,
            "dtype": args.dtype, "model": str(args.model), "users": users, "tokens": args.generate, "stop_at_eos": True, "dataset": str(args.dataset),
            "temperature": args.ar_temperature if args.ar else None, "top_k": args.ar_top_k if args.ar else None, "aux_seed": 0, "aux_seed_per_prompt": False}


def write_generations(path: Path, args: argparse.Namespace, row: dict, records: list[dict]) -> None:
    calls = sum(record["calls"] for record in records)
    aggregate = {"prompts": len(records), "calls": calls, "tokens": row["tokens"], "ms_per_call": row["ms_per_call"], "tokens_per_call": row["tokens"] / calls if calls else 0.0,
                 "tokens_per_second": row["tokens_per_second"], "e2e_tokens_per_second": row["e2e_tokens_per_second"]}
    path.write_text(json.dumps({"config": generation_config(args, row["users"]), "aggregate": aggregate, "results": records}, indent=1))


def write_histogram(path: Path, args: argparse.Namespace, row: dict, records: list[dict]) -> None:
    raw = histogram(records, clip=False)
    path.write_text(json.dumps({"tokens_per_call": raw, "clipped_tokens_per_call": histogram(records, clip=True), "source": "plm-batch-bench real mode, GH200",
                                "checkpoint": str(args.model), "match": args.match, "k": args.k, "dtype": args.dtype, "users": row["users"],
                                "prompts_covered": len(records), "max_tokens": args.generate, "calls": sum(raw.values()),
                                "mean_tokens_per_call": mean_tokens_per_call(raw), "clipped_mean_tokens_per_call": row["clipped_tokens_per_call"]}, indent=1))


def save(args: argparse.Namespace, row: dict, records: list[dict]) -> None:
    if args.generations:
        write_generations(per_users_path(args.generations, row["users"]), args, row, records)
    if args.histogram_out and not args.ar:
        write_histogram(per_users_path(args.histogram_out, row["users"]), args, row, records)
