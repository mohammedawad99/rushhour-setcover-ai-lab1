"""Compare a produced solutions file to the reference solutions, by length."""

import argparse
import csv
import sys
from pathlib import Path


def read_lines(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    while lines and lines[-1].strip() == "":
        lines.pop()
    return lines


def token_count(line):
    """Number of move tokens on a line, or None if the line is FAILED."""
    s = line.strip()
    if s == "" or s == "FAILED":
        return None
    return len(s.split())


def main():
    parser = argparse.ArgumentParser(description="Compare produced solution lengths to the reference solutions.")
    parser.add_argument("--reference", required=True, help="Reference solutions file (40 lines).")
    parser.add_argument("--solutions", required=True, help="Produced solutions file (40 lines).")
    parser.add_argument("--out", required=True, help="CSV output path.")
    args = parser.parse_args()

    try:
        ref_lines = read_lines(args.reference)
        sol_lines = read_lines(args.solutions)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr); return 1

    if len(ref_lines) != 40:
        print(f"ERROR: reference has {len(ref_lines)} lines, expected 40", file=sys.stderr); return 1
    if len(sol_lines) != 40:
        print(f"ERROR: solutions has {len(sol_lines)} lines, expected 40", file=sys.stderr); return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    solved_count = 0
    shorter = 0
    equal = 0
    longer = 0
    diffs = []

    for i, (ref, sol) in enumerate(zip(ref_lines, sol_lines), start=1):
        rd = token_count(ref)
        sd = token_count(sol)
        solved = "Y" if sd is not None else "N"
        if sd is not None:
            solved_count += 1
        if rd is not None and sd is not None:
            diff = sd - rd
            shorter_flag = "Y" if diff < 0 else "N"
            equal_flag = "Y" if diff == 0 else "N"
            longer_flag = "Y" if diff > 0 else "N"
            diffs.append(diff)
            if diff < 0:
                shorter += 1
            elif diff == 0:
                equal += 1
            else:
                longer += 1
            diff_str = str(diff)
        else:
            shorter_flag = ""
            equal_flag = ""
            longer_flag = ""
            diff_str = ""
        rows.append({
            "problem": i,
            "reference_depth": rd if rd is not None else "",
            "solution_depth": sd if sd is not None else "",
            "depth_difference": diff_str,
            "shorter_than_reference": shorter_flag,
            "equal_length": equal_flag,
            "longer_than_reference": longer_flag,
            "solved": solved,
        })

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "problem", "reference_depth", "solution_depth", "depth_difference",
            "shorter_than_reference", "equal_length", "longer_than_reference", "solved",
        ])
        writer.writeheader()
        writer.writerows(rows)

    avg_diff = (sum(diffs) / len(diffs)) if diffs else 0.0
    print(f"Total: {len(rows)}")
    print(f"Solved: {solved_count}")
    print(f"Shorter: {shorter}")
    print(f"Equal: {equal}")
    print(f"Longer: {longer}")
    print(f"Average depth difference: {avg_diff:+.3f}")
    print(f"Output: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
