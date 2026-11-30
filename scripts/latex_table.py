"""The context x users table as LaTeX, rendered to PNG: tokens/s with ms/call beneath, AR against PTP per context.

    python scripts/latex_table.py baseline/gh200 --out baseline/gh200/table.png

Needs pdflatex (standalone, booktabs, multirow) and Ghostscript.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

PREAMBLE = r"""\documentclass[border=6pt]{standalone}
\usepackage{booktabs,multirow,xcolor,threeparttable}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\renewcommand{\arraystretch}{1.25}
\begin{document}
"""


def load(directory: Path) -> tuple[dict[tuple[int, str], dict[int, dict]], dict]:
    cells, settings = {}, {}
    for path in sorted(directory.glob("*.json")):
        result = json.loads(path.read_text())
        mode = "AR" if result["args"]["ar"] == "True" else "PLM"
        if mode == "PLM":
            settings = {"k": result["args"]["k"], "match": result["args"]["match"], "expected": result["expected_tokens_per_call"]}
        cells[(int(result["args"]["prompt_length"]), mode)] = {row["users"]: row for row in result["rows"]}
    return cells, settings


def cell(row: dict | None) -> str:
    if row is None:
        return r"\textcolor{gray}{--}"
    return rf"\shortstack{{{row['tokens_per_second']:,.0f}\\[-1pt]\scriptsize\textcolor{{gray}}{{{row['ms_per_call']:.1f} ms}}}}"


def context_label(length: int) -> str:
    return f"{length // 1024}k" if length % 1024 == 0 else str(length)


def latex(cells: dict[tuple[int, str], dict[int, dict]], settings: dict, gpu: str) -> str:
    users = sorted({count for rows in cells.values() for count in rows})
    lengths = sorted({length for length, _ in cells})
    lines = [PREAMBLE, r"\begin{threeparttable}", r"\begin{tabular}{ll" + "r" * len(users) + "}", r"\toprule",
             rf"& & \multicolumn{{{len(users)}}}{{c}}{{concurrent users}} \\", rf"\cmidrule(l){{3-{len(users) + 2}}}",
             "context & mode & " + " & ".join(map(str, users)) + r" \\", r"\midrule"]
    for index, length in enumerate(lengths):
        modes = [mode for mode in ("AR", "PLM") if (length, mode) in cells]
        for position, mode in enumerate(modes):
            label = rf"\multirow{{{len(modes)}}}{{*}}{{{context_label(length)}}}" if position == 0 else ""
            rows = cells[(length, mode)]
            lines.append(f"{label} & {mode} & " + " & ".join(cell(rows.get(count)) for count in users) + r" \\")
        if index < len(lengths) - 1:
            lines.append(r"\midrule")
    notes = [rf"Decode tokens/s over all users, with ms per call (one engine step) beneath. 1.3B, fp16, one {gpu}.",
             rf"PLM: $k={settings.get('k', '?')}$, {settings.get('match', '?')} acceptance, {settings.get('expected', 0):.2f} tokens/call drawn "
             r"from the post-trained 1.3B's histogram, with the real verify decode and acceptance test computed every round. "
             r"Past 149 users a call holds 149 rounds (token budget 16384 / width 110) and users take turns. "
             r"A dash: the KV cache cannot hold that many users."]
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize", *(rf"\item[] {note}" for note in notes), r"\end{tablenotes}",
              r"\end{threeparttable}", r"\end{document}"]
    return "\n".join(lines)


def render(tex: str, out: Path, dpi: int) -> None:
    with tempfile.TemporaryDirectory() as build:
        source = Path(build) / "table.tex"
        source.write_text(tex)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name], cwd=build, check=True, capture_output=True)
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", f"-r{dpi}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                        f"-sOutputFile={out.resolve()}", "table.pdf"], cwd=build, check=True)
    out.with_suffix(".tex").write_text(tex)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="GH200")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    cells, settings = load(args.directory)
    render(latex(cells, settings, args.gpu), args.out, args.dpi)


if __name__ == "__main__":
    main()
