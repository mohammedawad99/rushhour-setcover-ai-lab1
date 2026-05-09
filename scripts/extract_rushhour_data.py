"""Extract puzzles and reference solutions from the official rh.txt file."""

import argparse
import re
import sys
from pathlib import Path


PUZZLE_BLOCK_START = "--- RH-input ---"
PUZZLE_BLOCK_END = "--- end RH-input ---"

# Reference move tokens look like "CL3", "OD3", "XR5".
TOKEN_RE = re.compile(r"^[A-Z][LRUD][1-9][0-9]*$")


def extract_puzzles(text):
    """Return the list of 36-character puzzle strings between the RH-input markers."""
    lines = text.splitlines()
    puzzles = []
    in_block = False
    for line in lines:
        s = line.strip()
        if s == PUZZLE_BLOCK_START:
            in_block = True
            continue
        if s == PUZZLE_BLOCK_END:
            break
        if in_block and s:
            puzzles.append(s)
    return puzzles


def extract_solutions(text):
    """Return the list of reference solutions, one move-token string per puzzle.

    Solutions are introduced by 'Soln:' and may continue on indented
    follow-up lines until a line ending with '.'. Tokens are collected
    across continuations, the trailing '.' is stripped, and tokens are
    joined with single spaces.
    """
    lines = text.splitlines()
    solutions = []
    i = 0
    while i < len(lines):
        m = re.match(r"\s*Soln:\s*(.*)", lines[i])
        if m:
            collected = m.group(1).strip()
            while not collected.rstrip().endswith("."):
                i += 1
                if i >= len(lines):
                    break
                collected += " " + lines[i].strip()
            collected = collected.rstrip()
            if collected.endswith("."):
                collected = collected[:-1].rstrip()
            tokens = collected.split()
            solutions.append(" ".join(tokens))
        i += 1
    return solutions


def main():
    parser = argparse.ArgumentParser(description="Extract puzzles and reference solutions from rh.txt.")
    parser.add_argument("--source", required=True, help="Path to the official rh.txt file.")
    parser.add_argument("--puzzles-out", required=True, help="Where to write the 40 puzzle strings.")
    parser.add_argument("--solutions-out", required=True, help="Where to write the 40 reference solution lines.")
    args = parser.parse_args()

    src = Path(args.source)
    if not src.is_file():
        print(f"ERROR: source not found: {src}", file=sys.stderr); return 1
    text = src.read_text(encoding="utf-8")

    puzzles = extract_puzzles(text)
    if len(puzzles) != 40:
        print(f"ERROR: expected 40 puzzles, found {len(puzzles)}", file=sys.stderr); return 1
    for i, p in enumerate(puzzles, start=1):
        if len(p) != 36:
            print(f"ERROR: puzzle {i} has {len(p)} characters, expected 36", file=sys.stderr); return 1

    solutions = extract_solutions(text)
    if len(solutions) != 40:
        print(f"ERROR: expected 40 reference solutions, found {len(solutions)}", file=sys.stderr); return 1
    for i, s in enumerate(solutions, start=1):
        for tok in s.split():
            if not TOKEN_RE.match(tok):
                print(f"ERROR: reference solution {i} has bad token {tok!r}", file=sys.stderr); return 1

    pz_path = Path(args.puzzles_out)
    pz_path.parent.mkdir(parents=True, exist_ok=True)
    pz_path.write_text("\n".join(puzzles) + "\n", encoding="utf-8")

    sol_path = Path(args.solutions_out)
    sol_path.parent.mkdir(parents=True, exist_ok=True)
    sol_path.write_text("\n".join(solutions) + "\n", encoding="utf-8")

    print(f"Puzzles written: {len(puzzles)} -> {pz_path}")
    print(f"Reference solutions written: {len(solutions)} -> {sol_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
