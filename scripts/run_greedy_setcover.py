"""Run the greedy baseline on a single SCP instance."""

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.setcover.greedy import greedy_solve, solution_covers_all
from src.setcover.parser import read_instance


def main():
    parser = argparse.ArgumentParser(description="Run greedy Set Cover on one OR-Library instance.")
    parser.add_argument("--instance", required=True, help="Path to a SCP file.")
    parser.add_argument("--out", default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    try:
        inst = read_instance(args.instance)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    try:
        t0 = time.perf_counter()
        chosen, total = greedy_solve(inst)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    covers_all = solution_covers_all(inst, chosen)

    total_int = int(total)

    print(f"Instance: {inst.name}")
    print(f"m, n: {inst.m}, {inst.n}")
    print(f"Chosen subset count: {len(chosen)}")
    print(f"Total cost: {total_int}")
    print(f"Covers all: {'yes' if covers_all else 'no'}")
    print(f"Runtime (ms): {elapsed_ms:.3f}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        chosen_str = " ".join(str(j + 1) for j in chosen)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "instance", "m", "n", "chosen_count", "total_cost",
                "covers_all", "runtime_ms", "chosen_subsets_1_based",
            ])
            writer.writerow([
                inst.name, inst.m, inst.n, len(chosen), total_int,
                "yes" if covers_all else "no", f"{elapsed_ms:.3f}", chosen_str,
            ])
        print(f"Output: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
