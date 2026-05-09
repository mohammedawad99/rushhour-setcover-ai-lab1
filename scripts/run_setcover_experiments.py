"""Run repeated GA experiments on Set Cover and aggregate the results.

Features:
- Progress prints before and after every GA run.
- Incremental CSV writing with flush after every row, so partial
  progress is visible and survives an interruption.
- Resume support: existing rows in runs_summary.csv are detected by
  (instance, config, seed, population_size, generations_requested)
  and re-running the same command skips them.
- Optional process-level parallelism via --workers. Only the main
  process writes CSV files.
"""

import argparse
import csv
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.setcover.ga import run_ga
from src.setcover.greedy import greedy_solve, solution_covers_all
from src.setcover.parser import read_instance


REQUIRED_STEMS = [
    "scp41", "scp42", "scp43", "scp44",
    "scp51", "scp52", "scp53",
    "scpa1", "scpa2", "scpa3",
]

CONFIGS = [
    ("crossover_only", {"mutation_rate": 0.0, "crossover_rate": 0.8}),
    ("mutation_only", {"mutation_rate": 0.05, "crossover_rate": 0.0}),
    ("crossover_mutation", {"mutation_rate": 0.05, "crossover_rate": 0.8}),
]

TMP_INSTANCE_NAME = "tmp_exp_scp.txt"
TMP_INSTANCE_TEXT = """4 5
3 2 4 1 5
2 1 2
2 2 3
2 3 4
2 4 5
"""

RUNS_FIELDS = [
    "instance", "m", "n", "config", "seed",
    "population_size", "generations_requested", "generations_run",
    "mutation_rate", "crossover_rate",
    "greedy_cost", "ga_best_cost", "chosen_count", "covers_all", "runtime_ms",
]

GEN_FIELDS = [
    "instance", "config", "seed",
    "generation", "best_fitness", "average_fitness", "worst_fitness", "std_fitness",
    "best_cost", "best_cost_so_far", "average_cost", "cumulative_time_ms",
    "selection_pressure", "diversity_hamming", "diversity_entropy",
]

CONFIG_SUMMARY_FIELDS = [
    "config", "runs", "avg_best_cost", "best_cost", "worst_cost",
    "std_best_cost", "avg_runtime_ms", "avg_generations_run",
    "avg_greedy_cost", "avg_gap_from_greedy",
]

INSTANCE_SUMMARY_FIELDS = [
    "instance", "config", "runs", "avg_best_cost", "best_cost", "worst_cost",
    "std_best_cost", "avg_runtime_ms", "greedy_cost",
]


def parse_seeds(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_only(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def stats_block(rows):
    """Return common per-cost stats over a list of run dicts."""
    costs = [r["ga_best_cost"] for r in rows]
    runtimes = [r["runtime_ms"] for r in rows]
    return {
        "runs": len(rows),
        "avg_best_cost": sum(costs) / len(costs),
        "best_cost": min(costs),
        "worst_cost": max(costs),
        "std_best_cost": statistics.pstdev(costs) if len(costs) > 1 else 0.0,
        "avg_runtime_ms": sum(runtimes) / len(runtimes),
    }


def execute_run(task):
    """Run one (instance, config, seed) and return (runs_row, gen_rows).

    This is a top-level function so it can be sent to a process pool.
    """
    inst_path_str, config_name, params, seed, pop, gens = task
    inst = read_instance(Path(inst_path_str))
    _, greedy_cost = greedy_solve(inst)
    greedy_cost = int(greedy_cost)

    t0 = time.perf_counter()
    result = run_ga(
        instance=inst,
        population_size=pop,
        generations=gens,
        mutation_rate=params["mutation_rate"],
        crossover_rate=params["crossover_rate"],
        seed=seed,
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    chosen_indices = [j for j, b in enumerate(result["best_chromosome"]) if b]
    covers_all = solution_covers_all(inst, chosen_indices)

    runs_row = {
        "instance": inst.name,
        "m": inst.m,
        "n": inst.n,
        "config": config_name,
        "seed": seed,
        "population_size": pop,
        "generations_requested": gens,
        "generations_run": result["generations_run"],
        "mutation_rate": params["mutation_rate"],
        "crossover_rate": params["crossover_rate"],
        "greedy_cost": greedy_cost,
        "ga_best_cost": int(result["best_cost"]),
        "chosen_count": len(chosen_indices),
        "covers_all": "yes" if covers_all else "no",
        "runtime_ms": f"{runtime_ms:.3f}",
    }

    gen_rows = []
    for s in result["stats"]:
        gen_rows.append({
            "instance": inst.name,
            "config": config_name,
            "seed": seed,
            "generation": s["generation"],
            "best_fitness": f"{s['best_fitness']:.6f}",
            "average_fitness": f"{s['average_fitness']:.6f}",
            "worst_fitness": f"{s['worst_fitness']:.6f}",
            "std_fitness": f"{s['std_fitness']:.6f}",
            "best_cost": int(s["best_cost"]),
            "best_cost_so_far": int(s["best_cost_so_far"]),
            "average_cost": f"{s['average_cost']:.3f}",
            "cumulative_time_ms": f"{s['cumulative_time_ms']:.3f}",
            "selection_pressure": f"{s['selection_pressure']:.6f}",
            "diversity_hamming": f"{s['diversity_hamming']:.6f}",
            "diversity_entropy": f"{s['diversity_entropy']:.6f}",
        })
    return runs_row, gen_rows


def read_completion_keys(runs_path):
    """Return set of (instance, config, seed, pop, gens) for runs already in runs_summary.csv."""
    if not runs_path.is_file():
        return set()
    keys = set()
    with runs_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                key = (
                    r["instance"], r["config"], int(r["seed"]),
                    int(r["population_size"]), int(r["generations_requested"]),
                )
                keys.add(key)
            except (KeyError, ValueError):
                continue
    return keys


def rebuild_aggregates(runs_path, config_path, instance_path):
    """Read runs_summary.csv and rewrite config_summary.csv + instance_summary.csv."""
    if not runs_path.is_file():
        return
    rows = []
    with runs_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "instance": r["instance"],
                "config": r["config"],
                "seed": int(r["seed"]),
                "ga_best_cost": int(r["ga_best_cost"]),
                "greedy_cost": int(r["greedy_cost"]),
                "runtime_ms": float(r["runtime_ms"]),
                "generations_run": int(r["generations_run"]),
            })

    by_config = defaultdict(list)
    by_inst_config = defaultdict(list)
    inst_order = []
    for r in rows:
        by_config[r["config"]].append(r)
        by_inst_config[(r["instance"], r["config"])].append(r)
        if r["instance"] not in inst_order:
            inst_order.append(r["instance"])

    config_rows = []
    for config_name, _ in CONFIGS:
        cfg_rows = by_config.get(config_name, [])
        if not cfg_rows:
            continue
        s = stats_block(cfg_rows)
        avg_gens_run = sum(r["generations_run"] for r in cfg_rows) / len(cfg_rows)
        avg_greedy = sum(r["greedy_cost"] for r in cfg_rows) / len(cfg_rows)
        avg_gap = sum(r["ga_best_cost"] - r["greedy_cost"] for r in cfg_rows) / len(cfg_rows)
        config_rows.append({
            "config": config_name,
            "runs": s["runs"],
            "avg_best_cost": f"{s['avg_best_cost']:.3f}",
            "best_cost": s["best_cost"],
            "worst_cost": s["worst_cost"],
            "std_best_cost": f"{s['std_best_cost']:.3f}",
            "avg_runtime_ms": f"{s['avg_runtime_ms']:.3f}",
            "avg_generations_run": f"{avg_gens_run:.3f}",
            "avg_greedy_cost": f"{avg_greedy:.3f}",
            "avg_gap_from_greedy": f"{avg_gap:.3f}",
        })

    with config_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CONFIG_SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(config_rows)

    instance_rows = []
    for inst_name in inst_order:
        for config_name, _ in CONFIGS:
            ic_rows = by_inst_config.get((inst_name, config_name), [])
            if not ic_rows:
                continue
            s = stats_block(ic_rows)
            instance_rows.append({
                "instance": inst_name,
                "config": config_name,
                "runs": s["runs"],
                "avg_best_cost": f"{s['avg_best_cost']:.3f}",
                "best_cost": s["best_cost"],
                "worst_cost": s["worst_cost"],
                "std_best_cost": f"{s['std_best_cost']:.3f}",
                "avg_runtime_ms": f"{s['avg_runtime_ms']:.3f}",
                "greedy_cost": ic_rows[0]["greedy_cost"],
            })

    with instance_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INSTANCE_SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(instance_rows)


def main():
    parser = argparse.ArgumentParser(description="Repeated GA experiments on Set Cover.")
    parser.add_argument("--instances-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pop", required=True, type=int)
    parser.add_argument("--gens", required=True, type=int)
    parser.add_argument("--seeds", required=True, help="Comma-separated integer seeds.")
    parser.add_argument("--only", default=None, help="Comma-separated instance stems to limit to.")
    parser.add_argument("--small-test", action="store_true",
                        help="Run a tiny internal test on a temporary 4x5 instance.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel worker processes (1 = sequential).")
    args = parser.parse_args()

    if args.pop <= 0:
        print("ERROR: --pop must be > 0", file=sys.stderr); return 1
    if args.gens <= 0:
        print("ERROR: --gens must be > 0", file=sys.stderr); return 1
    if args.workers < 1:
        print("ERROR: --workers must be >= 1", file=sys.stderr); return 1

    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as e:
        print(f"ERROR: bad --seeds value: {e}", file=sys.stderr); return 1
    if not seeds:
        print("ERROR: --seeds is empty", file=sys.stderr); return 1

    only = parse_only(args.only) if args.only else None

    instances_dir = Path(args.instances_dir)
    if not instances_dir.is_dir() and not args.small_test:
        print(f"ERROR: --instances-dir does not exist: {instances_dir}", file=sys.stderr); return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instances_to_run = []
    tmp_path = None

    if args.small_test:
        tmp_path = out_dir / TMP_INSTANCE_NAME
        tmp_path.write_text(TMP_INSTANCE_TEXT, encoding="utf-8")
        instances_to_run.append(tmp_path)
        print("Running small internal test on a temporary 4x5 instance.")
    else:
        present = {p.stem: p for p in sorted(instances_dir.glob("*.txt"))}
        wanted = only if only else REQUIRED_STEMS
        for stem in wanted:
            if stem in present:
                instances_to_run.append(present[stem])
        missing = [s for s in wanted if s not in present]
        if missing:
            print(f"Missing required SCP files: {', '.join(missing)}")
        if not instances_to_run:
            print(
                "ERROR: no SCP files found to run. Use --small-test for an "
                "internal test or place files under --instances-dir.",
                file=sys.stderr,
            )
            return 1

    runs_path = out_dir / "runs_summary.csv"
    gen_path = out_dir / "generation_stats.csv"
    config_path = out_dir / "config_summary.csv"
    instance_path = out_dir / "instance_summary.csv"

    completed = read_completion_keys(runs_path)

    # Build the task list, skipping anything already finished.
    tasks = []
    for inst_path in instances_to_run:
        inst_name = inst_path.stem
        for config_name, params in CONFIGS:
            for seed in seeds:
                key = (inst_name, config_name, seed, args.pop, args.gens)
                if key in completed:
                    print(
                        f"Skipping completed run: instance={inst_name}, "
                        f"config={config_name}, seed={seed}"
                    )
                    continue
                tasks.append((str(inst_path), config_name, params, seed, args.pop, args.gens))

    total = len(tasks)

    runs_exists = runs_path.is_file()
    gen_exists = gen_path.is_file()
    runs_f = runs_path.open("a" if runs_exists else "w", encoding="utf-8", newline="")
    gen_f = gen_path.open("a" if gen_exists else "w", encoding="utf-8", newline="")
    runs_writer = csv.DictWriter(runs_f, fieldnames=RUNS_FIELDS)
    gen_writer = csv.DictWriter(gen_f, fieldnames=GEN_FIELDS)
    if not runs_exists:
        runs_writer.writeheader()
        runs_f.flush()
    if not gen_exists:
        gen_writer.writeheader()
        gen_f.flush()

    try:
        if total == 0:
            print("No new runs to execute.")
        elif args.workers <= 1:
            for i, task in enumerate(tasks, start=1):
                inst_name = Path(task[0]).stem
                config_name = task[1]
                seed = task[3]
                print(f"Running {i}/{total}: instance={inst_name}, config={config_name}, seed={seed}")
                runs_row, gen_rows = execute_run(task)
                runs_writer.writerow(runs_row)
                runs_f.flush()
                for r in gen_rows:
                    gen_writer.writerow(r)
                gen_f.flush()
                print(
                    f"Finished {i}/{total}: best_cost={runs_row['ga_best_cost']}, "
                    f"covers_all={runs_row['covers_all']}, "
                    f"runtime_ms={runs_row['runtime_ms']}"
                )
        else:
            print(f"Running {total} tasks with {args.workers} worker processes.")
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                future_to_task = {ex.submit(execute_run, t): t for t in tasks}
                done = 0
                for fut in as_completed(future_to_task):
                    done += 1
                    t = future_to_task[fut]
                    inst_name = Path(t[0]).stem
                    config_name = t[1]
                    seed = t[3]
                    try:
                        runs_row, gen_rows = fut.result()
                    except Exception as e:
                        print(
                            f"ERROR in run instance={inst_name}, config={config_name}, "
                            f"seed={seed}: {e}",
                            file=sys.stderr,
                        )
                        continue
                    runs_writer.writerow(runs_row)
                    runs_f.flush()
                    for r in gen_rows:
                        gen_writer.writerow(r)
                    gen_f.flush()
                    print(
                        f"Finished {done}/{total}: instance={runs_row['instance']}, "
                        f"config={runs_row['config']}, seed={runs_row['seed']}, "
                        f"best_cost={runs_row['ga_best_cost']}, "
                        f"covers_all={runs_row['covers_all']}, "
                        f"runtime_ms={runs_row['runtime_ms']}"
                    )
    finally:
        runs_f.close()
        gen_f.close()

    rebuild_aggregates(runs_path, config_path, instance_path)

    if tmp_path is not None and tmp_path.is_file():
        tmp_path.unlink()

    print(f"runs_summary.csv: {runs_path}")
    print(f"generation_stats.csv: {gen_path}")
    print(f"config_summary.csv: {config_path}")
    print(f"instance_summary.csv: {instance_path}")
    print(f"Skipped (already complete): {len(completed)}")
    print(f"Executed in this run: {total}")
    if args.small_test:
        print("This was a small internal test on a temporary instance; the temporary file has been deleted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
