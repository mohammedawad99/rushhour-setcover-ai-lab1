"""Generate Rush Hour puzzles by random walk + BFS verification."""

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rushhour.generator import generate_puzzles
from src.rushhour.parser import read_puzzles


def main():
    parser = argparse.ArgumentParser(description="Generate Rush Hour puzzles of a target solution depth.")
    parser.add_argument("--seed-puzzles", required=True, help="File with valid Rush Hour puzzles to seed the random walk.")
    parser.add_argument("--depth", required=True, type=int, help="Target BFS solution depth (in tokens).")
    parser.add_argument("--count", required=True, type=int, help="Number of puzzles to generate.")
    parser.add_argument("--seed", required=True, type=int, help="Random seed for reproducibility.")
    parser.add_argument("--timeout", required=True, type=float, help="BFS timeout per candidate, in seconds.")
    parser.add_argument("--max-attempts", type=int, default=2000, help="Stop after this many attempts.")
    parser.add_argument("--out", required=True, help="Output file for accepted puzzle strings.")
    parser.add_argument("--summary", default=None, help="Optional CSV summary path.")
    args = parser.parse_args()

    if args.depth <= 0:
        print(f"ERROR: --depth must be > 0, got {args.depth}", file=sys.stderr)
        return 1
    if args.count <= 0:
        print(f"ERROR: --count must be > 0, got {args.count}", file=sys.stderr)
        return 1
    if args.timeout <= 0:
        print(f"ERROR: --timeout must be > 0, got {args.timeout}", file=sys.stderr)
        return 1
    if args.max_attempts <= 0:
        print(f"ERROR: --max-attempts must be > 0, got {args.max_attempts}", file=sys.stderr)
        return 1

    try:
        seeds = read_puzzles(args.seed_puzzles)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    results = generate_puzzles(
        seed_puzzles=seeds,
        target_depth=args.depth,
        count=args.count,
        rng=rng,
        bfs_timeout=args.timeout,
        max_attempts=args.max_attempts,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s, _, _ in results:
            f.write(s + "\n")

    summary_path = None
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["puzzle_index", "puzzle", "verified_depth", "attempts_used"])
            for i, (s, d, a) in enumerate(results, start=1):
                writer.writerow([i, s, d, a])

    print(f"Requested count: {args.count}")
    print(f"Generated count: {len(results)}")
    print(f"Target depth: {args.depth}")
    print(f"Seed: {args.seed}")
    print(f"Max attempts: {args.max_attempts}")
    print(f"Output: {out_path}")
    if summary_path:
        print(f"Summary: {summary_path}")
    if len(results) < args.count:
        print(f"WARNING: only generated {len(results)} of {args.count} puzzles within {args.max_attempts} attempts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
