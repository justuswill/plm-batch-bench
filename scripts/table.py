"""Context length x users tables, decode tok/s and ms/call, for AR and PTP, from a sweep directory."""

import json
import sys
from pathlib import Path


def load(directory: Path) -> dict[str, dict[int, dict[int, dict]]]:
    grid: dict[str, dict[int, dict[int, dict]]] = {}
    for path in sorted(directory.glob("*.json")):
        result = json.loads(path.read_text())
        mode = "AR" if result["args"]["ar"] == "True" else f"PTP k={result['args']['k']}"
        for row in result["rows"]:
            row.setdefault("expected_tokens_per_second", row["tokens_per_second"] * result["expected_tokens_per_call"] / row["tokens_per_call"])
        grid.setdefault(mode, {})[int(result["args"]["prompt_length"])] = {row["users"]: row for row in result["rows"]}
    return grid


def table(rows_by_length: dict[int, dict[int, dict]], field: str, digits: int) -> str:
    users = sorted({count for rows in rows_by_length.values() for count in rows})
    lines = ["| context \\ users | " + " | ".join(map(str, users)) + " |", "|---" * (len(users) + 1) + "|"]
    for length in sorted(rows_by_length):
        rows = rows_by_length[length]
        lines.append(f"| {length} | " + " | ".join(f"{rows[count][field]:.{digits}f}" if count in rows else "–" for count in users) + " |")
    return "\n".join(lines)


def main() -> None:
    for mode, rows_by_length in load(Path(sys.argv[1])).items():
        print(f"\n### {mode}: decode tokens/s, all users, at the expected tokens/call\n\n{table(rows_by_length, 'expected_tokens_per_second', 0)}")
        print(f"\n### {mode}: ms/call\n\n{table(rows_by_length, 'ms_per_call', 2)}")
        if mode != "AR":
            print(f"\n### {mode}: measured tokens/call\n\n{table(rows_by_length, 'tokens_per_call', 2)}")


if __name__ == "__main__":
    main()
