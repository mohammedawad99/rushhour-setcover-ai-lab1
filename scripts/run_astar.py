"""Solve all 40 Rush Hour puzzles with A* and a chosen heuristic."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rushhour.board import Board
from src.rushhour.heuristics import available_heuristics, get_heuristic
from src.rushhour.move_format import encode_move
from src.rushhour.parser import difficulty_for_index, read_puzzles
from src.rushhour.search import astar


CSV_FIELDS = [
    "problem", "difficulty", "heuristic", "success", "depth", "nodes_expanded",
    "max_frontier_size", "time_ms", "failure_reason",
    "min_search_depth", "avg_search_depth", "max_search_depth",
    "heuristic_calls", "avg_heuristic_value",
]


def main():
    parser = argparse.ArgumentParser(description="Run A* on the puzzle file.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--timeout", required=True, type=float, help="Per-puzzle timeout in seconds.")
    parser.add_argument("--heuristic", required=True, help=f"One of {available_heuristics()}")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.timeout <= 0:
        print(f"ERROR: --timeout must be > 0, got {args.timeout}", file=sys.stderr)
        return 1

    try:
        h_func = get_heuristic(args.heuristic)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        puzzles = read_puzzles(args.input)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")

    solution_lines = []
    rows = []
    for i, puzzle_str in enumerate(puzzles, start=1):
        try:
            board = Board.from_string(puzzle_str)
        except ValueError as e:
            print(f"ERROR: puzzle {i} invalid: {e}", file=sys.stderr)
            return 1

        result = astar(board, h_func, args.timeout)
        solution_lines.append(
            " ".join(encode_move(m) for m in result.moves) if result.success else "FAILED"
        )
        rows.append({
            "problem": i,
            "difficulty": difficulty_for_index(i),
            "heuristic": args.heuristic,
            "success": "Y" if result.success else "N",
            "depth": result.depth,
            "nodes_expanded": result.nodes_expanded,
            "max_frontier_size": result.max_frontier_size,
            "time_ms": f"{result.elapsed_ms:.2f}",
            "failure_reason": result.failure_reason or "",
            "min_search_depth": result.min_search_depth,
            "avg_search_depth": f"{result.avg_search_depth:.3f}",
            "max_search_depth": result.max_search_depth,
            "heuristic_calls": result.heuristic_calls,
            "avg_heuristic_value": f"{result.avg_heuristic_value:.3f}",
        })

    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(solution_lines) + "\n")
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    n_total = len(rows)
    solved = [r for r in rows if r["success"] == "Y"]
    avg_depth = sum(r["depth"] for r in solved) / len(solved) if solved else 0.0
    avg_nodes = sum(r["nodes_expanded"] for r in rows) / n_total
    avg_time = sum(float(r["time_ms"]) for r in rows) / n_total
    avg_h = sum(float(r["avg_heuristic_value"]) for r in rows) / n_total
    avg_max_front = sum(r["max_frontier_size"] for r in rows) / n_total

    print(f"Heuristic: {args.heuristic}")
    print(f"Total puzzles: {n_total}")
    print(f"Solved: {len(solved)}")
    print(f"Failed: {n_total - len(solved)}")
    print(f"Average depth (solved only): {avg_depth:.2f}")
    print(f"Average nodes expanded: {avg_nodes:.2f}")
    print(f"Average time (ms): {avg_time:.2f}")
    print(f"Average heuristic value: {avg_h:.3f}")
    print(f"Average max frontier size: {avg_max_front:.2f}")
    print(f"Solutions written to: {out_path}")
    print(f"Summary written to: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
