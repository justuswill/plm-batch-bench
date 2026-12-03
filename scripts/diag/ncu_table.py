"""Compact per-kernel table from ``ncu --page raw --csv`` exports: time, clocks, DRAM, pipes, issue, stalls, occupancy, L2.

    python scripts/diag/ncu_table.py /iopsstor/scratch/cscs/jcwill/plm-runs/r5-diag/ncu/*-raw.csv
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

COLUMNS = [
    ("time us", "gpu__time_duration.sum", 1),
    ("SM GHz", "sm__cycles_elapsed.avg.per_second", 1),
    ("DRAM TB/s", "dram__bytes_read.sum.per_second", 1),
    ("DRAM GB", "dram__bytes_read.sum", 1),
    ("DRAM %pk", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", 1),
    ("L2 hit%", "lts__t_sector_hit_rate.pct", 1),
    ("regs", "launch__registers_per_thread", 1),
    ("grid", "launch__grid_size", 1),
    ("block", "launch__block_size", 1),
    ("smem KB/blk", "launch__shared_mem_per_block_dynamic", 1),
    ("occ warps%", "sm__warps_active.avg.pct_of_peak_sustained_active", 1),
    ("waves", "launch__waves_per_multiprocessor", 1),
    ("issue%", "smsp__issue_active.avg.pct_of_peak_sustained_active", 1),
    ("tensor%", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("xu%", "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed", 1),
    ("fma%", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("alu%", "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("issue%el", "sm__issue_active.avg.pct_of_peak_sustained_elapsed", 1),
    ("occ lim regs", "launch__occupancy_limit_registers", 1),
    ("occ lim smem", "launch__occupancy_limit_shared_mem", 1),
]
STALL = re.compile(r"smsp__average_warps_issue_stalled_(\w+)_per_issue_active\.ratio")


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open() as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    return header, [row for row in rows[2:] if len(row) == len(header)]


def number(value: str) -> float:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return float("nan")


def kernel_label(name: str) -> str:
    tile = re.search(r"CollectiveMainloopFwdSm90<(\d+), [^>]*>>, cute::tuple<cute::C<(\d+)>, cute::C<(\d+)>", name)
    if tile:
        return f"FA3 {tile[2]}x{tile[3]} st{tile[1]}"
    for pattern, label in (("FlashAttnFwdSm90", "FA3"), ("Combine", "combine"), ("FlashAttentionForwardSm90", "FA4"), ("flash", "flash?")):
        if pattern in name:
            return label
    return name[:24]


def main() -> None:
    for path in map(Path, sys.argv[1:]):
        header, rows = read_rows(path)
        index = {name: position for position, name in enumerate(header)}
        print(f"\n## {path.name}")
        print("| kernel | " + " | ".join(label for label, _, _ in COLUMNS) + " | top stalls (warps per issue) |")
        print("|---" * (len(COLUMNS) + 2) + "|")
        for row in rows:
            name = row[index["Kernel Name"]]
            cells = []
            for _, metric, factor in COLUMNS:
                cells.append(f"{number(row[index[metric]]) * factor:.3g}" if metric in index else "-")
            stalls = sorted(((number(row[position]), STALL.fullmatch(name_).group(1)) for name_, position in index.items() if STALL.fullmatch(name_)),
                            reverse=True)
            top = ", ".join(f"{reason} {value:.2f}" for value, reason in stalls[:6] if value == value)
            print(f"| {kernel_label(name)} | " + " | ".join(cells) + f" | {top} |")


if __name__ == "__main__":
    main()
