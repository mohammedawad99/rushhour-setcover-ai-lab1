"""Run one GA pass on a single Set Cover instance and write CSV stats."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.setcover.ga import run_ga
from src.setcover.greedy import solution_covers_all
from src.setcover.parser import read_instance


STATS_FIELDS = [
    "generation", "best_fitness", "average_fitness", "worst_fitness", "std_fitness",
    "best_cost", "best_cost_so_far", "average_cost", "cumulative_time_ms",
    "selection_pressure", "diversity_hamming", "diversity_entropy",
]


def main():
    parser = argparse.ArgumentParser(description="Run a single GA on a Set Cover instance.")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--pop", required=True, type=int)
    parser.add_argument("--gens", required=True, type=int)
    parser.add_argument("--mutation", required=True, type=float)
    parser.add_argument("--crossover", required=True, type=float)
    parser.add_argument("--out", required=True, help="Per-generation CSV path.")
    parser.add_argument("--summary", default=None, help="Optional one-row summary CSV path.")
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--tournament-k", type=int, default=3)
    parser.add_argument("--stagnation", type=int, default=0,
                        help="0 disables stagnation-based early stopping.")
    args = parser.parse_args()

    if args.pop <= 0:
        print("ERROR: --pop must be > 0", file=sys.stderr); return 1
    if args.gens <= 0:
        print("ERROR: --gens must be > 0", file=sys.stderr); return 1
    if not (0.0 <= args.mutation <= 1.0):
        print("ERROR: --mutation must be in [0, 1]", file=sys.stderr); return 1
    if not (0.0 <= args.crossover <= 1.0):
        print("ERROR: --crossover must be in [0, 1]", file=sys.stderr); return 1
    if args.elitism < 0 or args.elitism >= args.pop:
        print("ERROR: --elitism must be in [0, --pop)", file=sys.stderr); return 1
    if args.tournament_k < 1:
        print("ERROR: --tournament-k must be >= 1", file=sys.stderr); return 1
    if args.stagnation < 0:
        print("ERROR: --stagnation must be >= 0", file=sys.stderr); return 1

    try:
        inst = read_instance(args.instance)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr); return 1

    try:
        result = run_ga(
            instance=inst,
            population_size=args.pop,
            generations=args.gens,
            mutation_rate=args.mutation,
            crossover_rate=args.crossover,
            seed=args.seed,
            elitism=args.elitism,
            tournament_k=args.tournament_k,
            stagnation_limit=(args.stagnation if args.stagnation > 0 else None),
        )
    except Exception as e:
        print(f"ERROR: GA failed: {e}", file=sys.stderr); return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATS_FIELDS)
        writer.writeheader()
        for row in result["stats"]:
            writer.writerow({
                "generation": row["generation"],
                "best_fitness": f"{row['best_fitness']:.6f}",
                "average_fitness": f"{row['average_fitness']:.6f}",
                "worst_fitness": f"{row['worst_fitness']:.6f}",
                "std_fitness": f"{row['std_fitness']:.6f}",
                "best_cost": int(row["best_cost"]),
                "best_cost_so_far": int(row["best_cost_so_far"]),
                "average_cost": f"{row['average_cost']:.3f}",
                "cumulative_time_ms": f"{row['cumulative_time_ms']:.3f}",
                "selection_pressure": f"{row['selection_pressure']:.6f}",
                "diversity_hamming": f"{row['diversity_hamming']:.6f}",
                "diversity_entropy": f"{row['diversity_entropy']:.6f}",
            })

    chosen_indices = [j for j, b in enumerate(result["best_chromosome"]) if b]
    chosen_count = len(chosen_indices)
    covers_all = solution_covers_all(inst, chosen_indices)

    summary_path = None
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "instance", "m", "n", "seed", "population_size",
                "generations_requested", "generations_run", "mutation_rate",
                "crossover_rate", "best_cost", "chosen_count", "covers_all",
            ])
            writer.writerow([
                inst.name, inst.m, inst.n, args.seed, args.pop, args.gens,
                result["generations_run"], args.mutation, args.crossover,
                int(result["best_cost"]), chosen_count,
                "yes" if covers_all else "no",
            ])

    print(f"Instance: {inst.name}")
    print(f"m, n: {inst.m}, {inst.n}")
    print(f"Seed: {args.seed}")
    print(f"Population size: {args.pop}")
    print(f"Generations requested: {args.gens}")
    print(f"Generations run: {result['generations_run']}")
    print(f"Best cost: {int(result['best_cost'])}")
    print(f"Chosen count: {chosen_count}")
    print(f"Covers all: {'yes' if covers_all else 'no'}")
    print(f"Stats output: {out_path}")
    if summary_path:
        print(f"Summary output: {summary_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
