"""Warp-stall samples of one kernel by SASS opcode and by stall reason, from ``ncu --page source --csv --print-source sass``.

    python scripts/diag/sass_stalls.py fa4-sass.csv [--top 40]   # opcode table, then the hottest instructions with their context
"""

from __future__ import annotations

import argparse
import collections
import csv


def load(path: str) -> tuple[list[str], list[dict[str, str]]]:
    with open(path) as handle:
        rows = list(csv.reader(handle))
    start = next(index for index, row in enumerate(rows) if row and row[0] == "Address")
    header = rows[start]
    return header, [dict(zip(header, row)) for row in rows[start + 1:] if len(row) == len(header)]


def number(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return 0.0


def opcode(source: str) -> str:
    text = source.strip()
    if text.startswith("@"):
        text = text.split(None, 1)[1] if " " in text else text
    return text.split(" ")[0].rstrip(";")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    header, rows = load(args.path)
    reasons = [name for name in header if name.startswith("stall_") and "(Not Issued)" not in name]
    total = sum(number(row["Warp Stall Sampling (All Samples)"]) for row in rows)
    executed = sum(number(row["Instructions Executed"]) for row in rows)
    print(f"{len(rows)} SASS instructions, {total:.0f} samples, {executed:.0f} warp instructions executed")
    by_reason = collections.Counter()
    for row in rows:
        for reason in reasons:
            by_reason[reason] += number(row[reason])
    print("stall reasons (share of all samples): " + ", ".join(f"{reason[6:]} {100 * value / total:.1f}%" for reason, value in by_reason.most_common(12)))
    by_opcode = collections.defaultdict(lambda: [0.0, 0.0, collections.Counter()])
    for row in rows:
        entry = by_opcode[opcode(row["Source"])]
        entry[0] += number(row["Warp Stall Sampling (All Samples)"])
        entry[1] += number(row["Instructions Executed"])
        for reason in reasons:
            entry[2][reason[6:]] += number(row[reason])
    print("\n| opcode | samples % | warp inst executed % | top reasons |\n|---|---|---|---|")
    for name, (samples, count, stalls) in sorted(by_opcode.items(), key=lambda item: -item[1][0])[:25]:
        top = ", ".join(f"{reason} {100 * value / max(samples, 1):.0f}%" for reason, value in stalls.most_common(3) if value)
        print(f"| {name} | {100 * samples / total:.1f} | {100 * count / executed:.1f} | {top} |")
    print("\nhottest instructions (samples %, reason):")
    ranked = sorted(range(len(rows)), key=lambda index: -number(rows[index]["Warp Stall Sampling (All Samples)"]))[: args.top]
    for index in sorted(ranked):
        row = rows[index]
        samples = number(row["Warp Stall Sampling (All Samples)"])
        top = max(reasons, key=lambda reason: number(row[reason]))
        print(f"  {index:5d} {row['Address'][-5:]} {100 * samples / total:5.2f}% {top[6:]:>14}  exec {row['Instructions Executed']:>9}  {row['Source'].strip()[:90]}")


if __name__ == "__main__":
    main()
