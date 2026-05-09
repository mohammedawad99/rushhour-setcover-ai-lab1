"""Combine the BFS and A* summary CSVs into the final report tables."""

import argparse
import csv
import sys
from pathlib import Path


BFS_REQUIRED = {
    "problem", "difficulty", "success", "depth", "nodes_expanded",
    "max_frontier_size", "time_ms", "min_search_depth",
    "avg_search_depth", "max_search_depth",
}
ASTAR_REQUIRED = BFS_REQUIRED | {"heuristic", "avg_heuristic_value"}

DIFFICULTY_ORDER = ["Beginner", "Intermediate", "Advanced", "Expert"]
HEURISTIC_ORDER = [
    "BFS-uninformed",
    "A*-blocking",
    "A*-blocking_exit",
    "A*-blocking_dependency",
]


def compute_d_over_n(depth, nodes_expanded, success):
    """Penetration ratio d/N, or None if undefined."""
    if not success or nodes_expanded <= 0 or depth <= 0:
        return None
    return depth / nodes_expanded


def effective_branching_factor(nodes_expanded, depth, success):
    """Solve N = 1 + b + b^2 + ... + b^d for b by binary search.

    Returns None when the value is undefined.
    """
    if not success or depth <= 0 or nodes_expanded <= 1:
        return None
    target = float(nodes_expanded)

    def series(b):
        if b == 1.0:
            return float(depth + 1)
        return (b ** (depth + 1) - 1.0) / (b - 1.0)

    lo, hi = 0.0, 2.0
    safety = 0
    while series(hi) < target and safety < 60:
        hi *= 2.0
        safety += 1
    if series(hi) < target:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if series(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def fmt(value, digits=3):
    """Format a float with `digits` decimals, or 'N/A' for None."""
    return "N/A" if value is None else f"{value:.{digits}f}"


def read_csv(path, required, label):
    p = Path(path)
    if not p.is_file():
        print(f"ERROR: missing CSV for {label}: {p}", file=sys.stderr)
        sys.exit(1)
    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            print(f"ERROR: {label} CSV {p} is missing columns: {sorted(missing)}", file=sys.stderr)
            sys.exit(1)
        return list(reader)


def to_int(v):
    return int(v) if v not in (None, "") else 0


def to_float(v):
    return float(v) if v not in (None, "") else 0.0


def normalize(rows, fixed_name=None):
    """Convert raw CSV rows into a uniform dict shape."""
    out = []
    for r in rows:
        if fixed_name is not None:
            h_name, avg_h = fixed_name, 0.0
        else:
            h_name, avg_h = "A*-" + r["heuristic"], to_float(r.get("avg_heuristic_value"))
        out.append({
            "problem": to_int(r["problem"]),
            "difficulty": r["difficulty"],
            "heuristic_name": h_name,
            "success": r["success"] == "Y",
            "depth": to_int(r["depth"]),
            "nodes_expanded": to_int(r["nodes_expanded"]),
            "max_frontier_size": to_int(r["max_frontier_size"]),
            "time_ms": to_float(r["time_ms"]),
            "min_search_depth": to_int(r["min_search_depth"]),
            "avg_search_depth": to_float(r["avg_search_depth"]),
            "max_search_depth": to_int(r["max_search_depth"]),
            "avg_h": avg_h,
        })
    return out


def mean(values):
    return sum(values) / len(values) if values else 0.0


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_final(by_problem, out_dir):
    rows = []
    for prob in sorted(by_problem):
        for h in HEURISTIC_ORDER:
            r = by_problem[prob].get(h)
            if r is None:
                continue
            d_over_n = compute_d_over_n(r["depth"], r["nodes_expanded"], r["success"])
            ebf = effective_branching_factor(r["nodes_expanded"], r["depth"], r["success"])
            rows.append({
                "Problem": prob,
                "Heuristic name": h,
                "N": r["nodes_expanded"],
                "d/N": fmt(d_over_n, 6),
                "Success (Y/N)": "Y" if r["success"] else "N",
                "Time (ms)": f"{r['time_ms']:.2f}",
                "EBF": fmt(ebf, 4),
                "avg H value": f"{r['avg_h']:.3f}",
                "Min": r["min_search_depth"],
                "Avg": f"{r['avg_search_depth']:.3f}",
                "Max": r["max_search_depth"],
            })
    write_csv(
        out_dir / "final_search_table.csv",
        ["Problem", "Heuristic name", "N", "d/N", "Success (Y/N)",
         "Time (ms)", "EBF", "avg H value", "Min", "Avg", "Max"],
        rows,
    )
    return rows


def build_heuristic_summary(by_heuristic, out_dir):
    rows = []
    for h in HEURISTIC_ORDER:
        recs = by_heuristic.get(h, [])
        if not recs:
            continue
        solved = [r for r in recs if r["success"]]
        d_over_n_vals = [
            v for v in (compute_d_over_n(r["depth"], r["nodes_expanded"], True) for r in solved)
            if v is not None
        ]
        ebf_vals = [
            v for v in (effective_branching_factor(r["nodes_expanded"], r["depth"], True) for r in solved)
            if v is not None
        ]
        rows.append({
            "heuristic": h,
            "solved": len(solved),
            "total": len(recs),
            "avg_depth": f"{mean([r['depth'] for r in solved]):.3f}",
            "avg_N": f"{mean([r['nodes_expanded'] for r in recs]):.3f}",
            "avg_d_over_n": f"{mean(d_over_n_vals):.6f}",
            "avg_time_ms": f"{mean([r['time_ms'] for r in recs]):.3f}",
            "avg_EBF": f"{mean(ebf_vals):.4f}",
            "avg_H": f"{mean([r['avg_h'] for r in recs]):.3f}",
            "avg_Min": f"{mean([r['min_search_depth'] for r in recs]):.3f}",
            "avg_Avg": f"{mean([r['avg_search_depth'] for r in recs]):.3f}",
            "avg_Max": f"{mean([r['max_search_depth'] for r in recs]):.3f}",
        })
    write_csv(
        out_dir / "heuristic_summary.csv",
        ["heuristic", "solved", "total", "avg_depth", "avg_N",
         "avg_d_over_n", "avg_time_ms", "avg_EBF", "avg_H",
         "avg_Min", "avg_Avg", "avg_Max"],
        rows,
    )
    return rows


def build_difficulty_summary(by_heuristic, out_dir):
    rows = []
    for difficulty in DIFFICULTY_ORDER:
        for h in HEURISTIC_ORDER:
            recs = [r for r in by_heuristic.get(h, []) if r["difficulty"] == difficulty]
            if not recs:
                continue
            solved = [r for r in recs if r["success"]]
            ebf_vals = [
                v for v in (effective_branching_factor(r["nodes_expanded"], r["depth"], True) for r in solved)
                if v is not None
            ]
            rows.append({
                "difficulty": difficulty,
                "heuristic": h,
                "solved": len(solved),
                "total": len(recs),
                "avg_depth": f"{mean([r['depth'] for r in solved]):.3f}",
                "avg_N": f"{mean([r['nodes_expanded'] for r in recs]):.3f}",
                "avg_time_ms": f"{mean([r['time_ms'] for r in recs]):.3f}",
                "avg_EBF": f"{mean(ebf_vals):.4f}",
                "avg_H": f"{mean([r['avg_h'] for r in recs]):.3f}",
            })
    write_csv(
        out_dir / "difficulty_summary.csv",
        ["difficulty", "heuristic", "solved", "total",
         "avg_depth", "avg_N", "avg_time_ms", "avg_EBF", "avg_H"],
        rows,
    )
    return rows


def build_bfs_vs_astar(by_heuristic, out_dir):
    rows = []
    for h in HEURISTIC_ORDER:
        recs = by_heuristic.get(h, [])
        if not recs:
            continue
        solved = [r for r in recs if r["success"]]
        rows.append({
            "algorithm": h,
            "solved": len(solved),
            "total": len(recs),
            "avg_depth": f"{mean([r['depth'] for r in solved]):.3f}",
            "avg_nodes_expanded": f"{mean([r['nodes_expanded'] for r in recs]):.3f}",
            "avg_time_ms": f"{mean([r['time_ms'] for r in recs]):.3f}",
            "avg_max_frontier_size": f"{mean([r['max_frontier_size'] for r in recs]):.3f}",
        })
    write_csv(
        out_dir / "bfs_vs_astar_summary.csv",
        ["algorithm", "solved", "total", "avg_depth",
         "avg_nodes_expanded", "avg_time_ms", "avg_max_frontier_size"],
        rows,
    )
    return rows


def build_markdown(bfs_vs_astar_rows, out_dir):
    lines = [
        "# Rush Hour Statistics Summary",
        "",
        "Numbers are computed from the per-puzzle CSV summaries.",
        "",
        "## Solved per algorithm",
        "",
        "| Algorithm | Solved | Total |",
        "|---|---:|---:|",
    ]
    for r in bfs_vs_astar_rows:
        lines.append(f"| {r['algorithm']} | {r['solved']} | {r['total']} |")
    lines += [
        "",
        "## BFS vs A\\* (means across the 40 puzzles)",
        "",
        "| Algorithm | Avg depth (solved) | Avg N | Avg time (ms) | Avg max frontier |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in bfs_vs_astar_rows:
        lines.append(
            f"| {r['algorithm']} | {r['avg_depth']} | {r['avg_nodes_expanded']} "
            f"| {r['avg_time_ms']} | {r['avg_max_frontier_size']} |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- `blocking` and `blocking_exit` expand the same set of states because they "
        "differ by a constant `+1` per state, which leaves the relative ordering of "
        "`f = g + h` unchanged. Only `avg H value` differs.",
        "- `blocking_dependency` is not admissible. It tends to expand fewer nodes and "
        "run faster but may return a longer (still legal) solution.",
        "- The column is named `d/N` to match the assignment table header. The "
        "assignment prose elsewhere mentions `N/d`, the inverse.",
        "",
    ]
    md_path = out_dir / "rushhour_statistics_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main():
    parser = argparse.ArgumentParser(description="Build the Rush Hour report tables.")
    parser.add_argument("--bfs", required=True)
    parser.add_argument("--astar-blocking", required=True)
    parser.add_argument("--astar-blocking-exit", required=True)
    parser.add_argument("--astar-blocking-dependency", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    bfs_rows = read_csv(args.bfs, BFS_REQUIRED, "BFS")
    abk_rows = read_csv(args.astar_blocking, ASTAR_REQUIRED, "A*-blocking")
    abe_rows = read_csv(args.astar_blocking_exit, ASTAR_REQUIRED, "A*-blocking_exit")
    abd_rows = read_csv(args.astar_blocking_dependency, ASTAR_REQUIRED, "A*-blocking_dependency")

    all_records = (
        normalize(bfs_rows, fixed_name="BFS-uninformed")
        + normalize(abk_rows)
        + normalize(abe_rows)
        + normalize(abd_rows)
    )

    by_problem = {}
    by_heuristic = {}
    for r in all_records:
        by_problem.setdefault(r["problem"], {})[r["heuristic_name"]] = r
        by_heuristic.setdefault(r["heuristic_name"], []).append(r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_rows = build_final(by_problem, out_dir)
    heur_rows = build_heuristic_summary(by_heuristic, out_dir)
    diff_rows = build_difficulty_summary(by_heuristic, out_dir)
    bvsa_rows = build_bfs_vs_astar(by_heuristic, out_dir)
    md_path = build_markdown(bvsa_rows, out_dir)

    print(f"final_search_table.csv: {len(final_rows)} rows")
    print(f"heuristic_summary.csv: {len(heur_rows)} rows")
    print(f"difficulty_summary.csv: {len(diff_rows)} rows")
    print(f"bfs_vs_astar_summary.csv: {len(bvsa_rows)} rows")
    print(f"rushhour_statistics_summary.md: {md_path}")
    print(f"All tables written under: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
