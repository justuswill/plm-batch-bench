"""Tables from Nsight Systems SQLite exports.

    python scripts/diag/nsys_tables.py metrics sustain-k5.sqlite      # mean of every GPU metric inside each NVTX range
    python scripts/diag/nsys_tables.py engine engine-k5.sqlite        # kernel shares and GPU idle gaps of the steady engine steps

``engine`` cuts the timeline into steps at every ``--layers``-th long anchor kernel (the prefix attention, once per layer) of the
longest uninterrupted run of long anchors, and reports per kernel class the time per step and the GPU idle time per step.
"""

from __future__ import annotations

import argparse
import collections
import re
import sqlite3
import statistics


def metrics(path: str) -> None:
    db = sqlite3.connect(path)
    names = dict(db.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS"))
    ranges = db.execute("SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)) FROM NVTX_EVENTS WHERE end IS NOT NULL "
                        "ORDER BY start").fetchall()
    wanted = [metric_id for metric_id, name in names.items()
              if any(key in name for key in ("GPC Clock", "SYS Clock", "DRAM Read", "SM Active", "SM Issue", "Tensor Active", "Warp Occupancy",
                                              "Unallocated Warps", "DRAM Write"))]
    for start, end, text in ranges:
        span = end - start
        lo, hi = start + span // 4, end - span // 10
        values = []
        for metric_id in wanted:
            rows = db.execute("SELECT value FROM GPU_METRICS WHERE metricId = ? AND timestamp BETWEEN ? AND ?", (metric_id, lo, hi)).fetchall()
            values.append(f"{names[metric_id]}={statistics.fmean(row[0] for row in rows):.1f}" if rows else f"{names[metric_id]}=-")
        print(f"{text}: " + "  ".join(values))


def kernel_class(name: str) -> str:
    rules = (("FlashAttentionForwardSm90", "fa4 prefix"), ("FlashAttnFwdSm90", "fa3"), ("Combine", "split combine"), ("combine", "split combine"),
             ("round_attention", "round attn"), ("gemm", "gemm"), ("Gemm", "gemm"), ("sm90_xmma", "gemm"), ("nvjet", "gemm"), ("cutlass", "gemm"),
             ("rope", "rope+kv"), ("norm", "norm"), ("swiglu", "mlp act"), ("silu", "mlp act"), ("act_and_mul", "mlp act"))
    for pattern, label in rules:
        if pattern in name:
            return label
    return "other"


def engine(path: str, anchor: str, anchor_min_us: float, layers: int, exclude: str | None) -> None:
    """Steps are windows from one layer-0 anchor kernel (the prefix attention, long ones only) to the next: every ``layers`` anchors."""
    db = sqlite3.connect(path)
    kernels = db.execute("SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName ORDER BY k.start").fetchall()
    pattern = re.compile(anchor)
    excluded = re.compile(exclude) if exclude else None
    anchors = [index for index, (start, end, name) in enumerate(kernels) if pattern.search(name) and (end - start) / 1e3 >= anchor_min_us]
    # A step is ``layers`` consecutive long anchors with no other anchor (short ones: warm-up, prefill chunks) or excluded kernel between.
    runs, current = [], []
    for previous, index in zip([None] + anchors, anchors):
        between = kernels[previous + 1:index] if previous is not None else []
        if previous is None or any(pattern.search(name) or (excluded and excluded.search(name)) for _, _, name in between):
            runs.append(current)
            current = []
        current.append(index)
    runs.append(current)
    windows = [(run[i], run[i + layers]) for run in runs for i in range(0, len(run) - layers, layers)]
    windows = windows[len(windows) // 4:] if len(windows) > 8 else windows
    print(f"{len(anchors)} long anchors in {len(runs)} runs, {len(windows)} whole steps kept (the first quarter dropped)")
    per_class = collections.defaultdict(float)
    names = collections.defaultdict(float)
    busy_total = span_total = 0.0
    for first, last in windows:
        window = kernels[first:last]
        span_total += (kernels[last][0] - window[0][0]) / 1e3
        cursor = window[0][0]
        for start, end, name in window:
            per_class[kernel_class(name)] += (end - start) / 1e3
            names[name[:110]] += (end - start) / 1e3
            busy_total += max(0, end - max(start, cursor)) / 1e3
            cursor = max(cursor, end)
    count = max(len(windows), 1)
    print(f"step period {span_total / count / 1e3:.2f} ms, kernel-busy {busy_total / count / 1e3:.2f} ms, GPU idle {(span_total - busy_total) / count / 1e3:.3f} ms per step")
    for label, total in sorted(per_class.items(), key=lambda item: -item[1]):
        print(f"  {label:>14}: {total / count / 1e3:7.3f} ms/step  {100 * total / span_total:5.1f}% of the step")
    print("top kernels:")
    for name, total in sorted(names.items(), key=lambda item: -item[1])[:12]:
        print(f"  {total / count / 1e3:7.3f} ms/step  {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["metrics", "engine"])
    parser.add_argument("path")
    parser.add_argument("--anchor", default="FlashAttentionForwardSm90", help="a kernel each layer runs once (default: the FA4 prefix)")
    parser.add_argument("--anchor-min-us", type=float, default=200.0, help="anchors shorter than this (warm-up, prefill) are ignored")
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--exclude", help="regex: drop steps that run a matching kernel (e.g. prefill's causal FA3)")
    args = parser.parse_args()
    if args.mode == "metrics":
        metrics(args.path)
    else:
        engine(args.path, args.anchor, args.anchor_min_us, args.layers, args.exclude)


if __name__ == "__main__":
    main()
