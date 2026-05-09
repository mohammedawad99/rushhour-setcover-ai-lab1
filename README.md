# AI Lab Assignment 1 — Rush Hour and Set Cover

Solve a list of 6x6 Rush Hour puzzles with an uninformed search (BFS)
and with A\* using several heuristics, and solve OR-Library Set Cover
instances with a greedy baseline and a Genetic Algorithm.

## Setup

Requires Python 3.10+.

```
pip install -r requirements.txt
```

## Data layout

- `data/rushhour/rh.txt` — the original course file with puzzles and
  reference solutions, in the format provided by the assignment.
- `data/scp/scp*.txt` — OR-Library Set Cover instances (Beasley
  format).

`data/rushhour/puzzles.txt` and `data/rushhour/reference_solutions.txt`
are not shipped because they are produced from `rh.txt` by the
extraction script below.

## Extracting Rush Hour puzzles from rh.txt

```
python scripts/extract_rushhour_data.py --source data/rushhour/rh.txt --puzzles-out data/rushhour/puzzles.txt --solutions-out data/rushhour/reference_solutions.txt
```

This writes 40 puzzles (one per line, 36 characters each) and 40
reference solutions (one per line, encoded move tokens).

## Rush Hour input format

A plain text file with one 36-character puzzle per line. Letters
identify vehicles, `.` is empty. The red car is `X` and exits to the
right of row 3 (1-based). Puzzles 1–10 are Beginner, 11–20
Intermediate, 21–30 Advanced, 31–40 Expert.

## Running Rush Hour on a new input file

BFS, with a per-puzzle timeout in seconds:

```
python scripts/run_bfs.py --input <your_puzzles.txt> --timeout 10 --out <bfs_solutions.txt>
```

A\* with one of the heuristics
`zero`, `blocking`, `blocking_exit`, `blocking_dependency`:

```
python scripts/run_astar.py --input <your_puzzles.txt> --timeout 10 --heuristic blocking --out <astar_blocking_solutions.txt>
```

Each runner writes the solution lines (encoded move tokens or
`FAILED`) and a per-puzzle CSV summary alongside.

Validate a produced solutions file:

```
python scripts/validate_solutions.py --input <your_puzzles.txt> --solutions <bfs_solutions.txt>
```

Compare a produced solutions file to a reference (length-only):

```
python scripts/compare_reference_solutions.py --reference data/rushhour/reference_solutions.txt --solutions <bfs_solutions.txt> --out <comparison.csv>
```

## Generating Rush Hour puzzles of a target depth

```
python scripts/generate_puzzles.py --seed-puzzles data/rushhour/puzzles.txt --depth 12 --count 5 --seed 42 --timeout 5 --max-attempts 2000 --out <generated.txt> --summary <summary.csv>
```

## Running Set Cover on a new OR-Library instance

Greedy baseline:

```
python scripts/run_greedy_setcover.py --instance <path_to_scp.txt> --out <greedy.csv>
```

Single GA run:

```
python scripts/run_ga_setcover.py --instance <path_to_scp.txt> --seed 42 --pop 300 --gens 200 --mutation 0.05 --crossover 0.8 --out <ga_stats.csv> --summary <ga_summary.csv>
```

GA experiment across configurations and seeds (for a directory of
instances):

```
python scripts/run_setcover_experiments.py --instances-dir data/scp --out-dir <results_dir> --pop 300 --gens 200 --seeds 7,2026,999,123,42
```

## Building the report tables (Rush Hour)

```
python scripts/build_tables.py --bfs <bfs_summary.csv> --astar-blocking <astar_blocking_summary.csv> --astar-blocking-exit <astar_blocking_exit_summary.csv> --astar-blocking-dependency <astar_blocking_dependency_summary.csv> --out-dir <out_dir>
```

## Plots from Set Cover experiments

```
python scripts/plot_setcover_results.py --results-dir <results_dir> --out-dir <out_dir>
```
