"""Generate the report plots for the Set Cover GA experiment.

Reads the four CSVs produced by run_setcover_experiments.py and writes
six PNG files to the chosen output directory.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CONFIG_ORDER = ["crossover_only", "mutation_only", "crossover_mutation"]


def _require_columns(df, required, label):
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: {label} is missing columns: {missing}", file=sys.stderr)
        sys.exit(1)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Set Cover GA experiment results.")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = results_dir / "config_summary.csv"
    gen_path = results_dir / "generation_stats.csv"

    for path, label in [(config_path, "config_summary.csv"), (gen_path, "generation_stats.csv")]:
        if not path.is_file():
            print(f"ERROR: missing {label}: {path}", file=sys.stderr)
            return 1

    cfg_df = pd.read_csv(config_path)
    _require_columns(
        cfg_df,
        ["config", "avg_best_cost", "avg_gap_from_greedy"],
        "config_summary.csv",
    )
    cfg_df["config"] = pd.Categorical(cfg_df["config"], categories=CONFIG_ORDER, ordered=True)
    cfg_df = cfg_df.sort_values("config")

    gen_df = pd.read_csv(gen_path)
    _require_columns(
        gen_df,
        [
            "instance", "config", "seed", "generation",
            "best_fitness", "average_fitness", "worst_fitness",
            "best_cost_so_far",
            "selection_pressure", "diversity_entropy",
        ],
        "generation_stats.csv",
    )

    saved = []

    # 1. Avg best cost per config (bar).
    fig, ax = plt.subplots()
    ax.bar(cfg_df["config"].astype(str), cfg_df["avg_best_cost"].astype(float))
    ax.set_xlabel("config")
    ax.set_ylabel("avg_best_cost")
    ax.set_title("Average best cost by configuration (lower is better)")
    p = out_dir / "config_avg_best_cost.png"
    _save(fig, p)
    saved.append(p)

    # 2. Avg gap from greedy per config (bar with zero line).
    fig, ax = plt.subplots()
    ax.bar(cfg_df["config"].astype(str), cfg_df["avg_gap_from_greedy"].astype(float))
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("config")
    ax.set_ylabel("avg_gap_from_greedy")
    ax.set_title("Avg gap from greedy by configuration (negative is better)")
    p = out_dir / "config_avg_gap_from_greedy.png"
    _save(fig, p)
    saved.append(p)

    # 3. Convergence: mean best_cost_so_far per generation per config.
    fig, ax = plt.subplots()
    for cfg in CONFIG_ORDER:
        sub = gen_df[gen_df["config"] == cfg]
        if sub.empty:
            continue
        series = sub.groupby("generation")["best_cost_so_far"].mean()
        ax.plot(series.index, series.values, label=cfg)
    ax.set_xlabel("generation")
    ax.set_ylabel("mean best_cost_so_far")
    ax.set_title("Convergence: mean best cost so far by config")
    ax.legend()
    p = out_dir / "convergence_best_cost_so_far.png"
    _save(fig, p)
    saved.append(p)

    # 4. crossover_only: best / average / worst fitness over generations.
    sub = gen_df[gen_df["config"] == "crossover_only"]
    fig, ax = plt.subplots()
    for col in ["best_fitness", "average_fitness", "worst_fitness"]:
        if sub.empty:
            break
        series = sub.groupby("generation")[col].mean()
        ax.plot(series.index, series.values, label=col)
    ax.set_xlabel("generation")
    ax.set_ylabel("mean fitness")
    ax.set_title("crossover_only: best / average / worst fitness over generations")
    ax.legend()
    p = out_dir / "fitness_crossover_only.png"
    _save(fig, p)
    saved.append(p)

    # 5. Mean diversity entropy per generation per config.
    fig, ax = plt.subplots()
    for cfg in CONFIG_ORDER:
        sub = gen_df[gen_df["config"] == cfg]
        if sub.empty:
            continue
        series = sub.groupby("generation")["diversity_entropy"].mean()
        ax.plot(series.index, series.values, label=cfg)
    ax.set_xlabel("generation")
    ax.set_ylabel("mean diversity entropy")
    ax.set_title("Diversity (entropy) over generations by config")
    ax.legend()
    p = out_dir / "diversity_entropy_by_config.png"
    _save(fig, p)
    saved.append(p)

    # 6. Mean selection pressure per generation per config.
    fig, ax = plt.subplots()
    for cfg in CONFIG_ORDER:
        sub = gen_df[gen_df["config"] == cfg]
        if sub.empty:
            continue
        series = sub.groupby("generation")["selection_pressure"].mean()
        ax.plot(series.index, series.values, label=cfg)
    ax.set_xlabel("generation")
    ax.set_ylabel("mean selection pressure")
    ax.set_title("Selection pressure over generations by config")
    ax.legend()
    p = out_dir / "selection_pressure_by_config.png"
    _save(fig, p)
    saved.append(p)

    print(f"Saved {len(saved)} plots to {out_dir}")
    for p in saved:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
