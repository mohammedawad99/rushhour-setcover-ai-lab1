"""Verify that a solutions file applies legally to the puzzle file.

Each non-FAILED line must be a sequence of legal in-board moves
followed by the X exit move from the resulting board.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rushhour.board import BOARD_SIZE, RED_CAR, Board
from src.rushhour.move_format import parse_move_token
from src.rushhour.parser import read_puzzles


def looks_like_exit(board, move):
    if move.car != RED_CAR or move.direction != "R":
        return False
    c_min = board.get_vehicle(RED_CAR).cells[0][1]
    return move.steps == BOARD_SIZE - c_min


def validate_one(puzzle_str, solution_line):
    s = solution_line.strip()
    if s == "FAILED":
        return ("failed", None)
    try:
        board = Board.from_string(puzzle_str)
    except ValueError as e:
        return ("invalid", f"puzzle string: {e}")

    tokens = s.split()
    if not tokens:
        return ("invalid", "empty solution line")

    last_idx = len(tokens) - 1
    for ti, tok in enumerate(tokens):
        try:
            mv = parse_move_token(tok)
        except ValueError as e:
            return ("invalid", f"token {ti + 1} {tok!r}: {e}")

        if ti == last_idx:
            if not looks_like_exit(board, mv):
                return ("invalid", f"final token {tok!r} is not a legal exit move shape")
            if not board.can_exit():
                return ("invalid", f"final token {tok!r} not legal: exit path is not clear")
            return ("valid", None)

        try:
            board = board.apply_move(mv)
        except ValueError as e:
            return ("invalid", f"token {ti + 1} {tok!r}: {e}")
    return ("invalid", "no tokens processed")


def main():
    parser = argparse.ArgumentParser(description="Validate a Rush Hour solutions file.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--solutions", required=True)
    args = parser.parse_args()

    try:
        puzzles = read_puzzles(args.input)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    sol_path = Path(args.solutions)
    if not sol_path.is_file():
        print(f"ERROR: solutions file not found: {sol_path}", file=sys.stderr)
        return 1

    with sol_path.open("r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    while lines and lines[-1].strip() == "":
        lines.pop()

    if len(lines) != len(puzzles):
        print(
            f"ERROR: solution count mismatch: {len(lines)} solutions vs {len(puzzles)} puzzles",
            file=sys.stderr,
        )
        return 1

    valid = failed = invalid = 0
    invalid_details = []
    for i, (p, line) in enumerate(zip(puzzles, lines), start=1):
        kind, err = validate_one(p, line)
        if kind == "valid":
            valid += 1
        elif kind == "failed":
            failed += 1
        else:
            invalid += 1
            invalid_details.append((i, err))

    print(f"Solutions file: {sol_path}")
    print(f"Total: {len(puzzles)}")
    print(f"Valid solved lines: {valid}")
    print(f"FAILED lines: {failed}")
    print(f"Invalid lines: {invalid}")
    for i, err in invalid_details:
        print(f"  puzzle {i}: {err}", file=sys.stderr)
    return 1 if invalid > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
