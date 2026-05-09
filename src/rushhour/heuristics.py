"""Heuristic functions for A* on Rush Hour.

Each heuristic returns a numeric estimate of the remaining cost in
move tokens (the same cost unit used by the search).
"""

from .board import BOARD_SIZE, EMPTY_CELL, EXIT_ROW, RED_CAR


def h_zero(board):
    """Always 0; turns A* into uniform-cost search."""
    return 0


def h_blocking(board):
    """Distinct vehicles directly blocking X on the exit row.

    Admissible and monotonic: every blocker must move at least once.
    """
    x = board.get_vehicle(RED_CAR)
    c_max = x.cells[-1][1]
    grid = board.occupancy_grid()
    blockers = set()
    for c in range(c_max + 1, BOARD_SIZE):
        ch = grid[EXIT_ROW][c]
        if ch != EMPTY_CELL and ch != RED_CAR:
            blockers.add(ch)
    return len(blockers)


def h_blocking_plus_exit(board):
    """h_blocking + 1 for the unavoidable exit move (1 if X can already exit)."""
    if board.can_exit():
        return 1
    return h_blocking(board) + 1


def h_blocking_dependency(board):
    """h_blocking_exit plus 1 per vertical blocker stuck between two
    immediate obstacles. Aggressive and *not* admissible.
    """
    base = h_blocking_plus_exit(board)
    if board.can_exit():
        return base

    x = board.get_vehicle(RED_CAR)
    c_max = x.cells[-1][1]
    grid = board.occupancy_grid()

    seen = set()
    blockers = []
    for c in range(c_max + 1, BOARD_SIZE):
        ch = grid[EXIT_ROW][c]
        if ch != EMPTY_CELL and ch != RED_CAR and ch not in seen:
            seen.add(ch)
            blockers.append(ch)

    extra = 0
    for name in blockers:
        v = board.get_vehicle(name)
        if v.orientation != "V":
            continue
        r_min, r_max = v.cells[0][0], v.cells[-1][0]
        c = v.cells[0][1]
        up_blocked = (r_min == 0) or (grid[r_min - 1][c] != EMPTY_CELL)
        down_blocked = (r_max == BOARD_SIZE - 1) or (grid[r_max + 1][c] != EMPTY_CELL)
        if up_blocked and down_blocked:
            extra += 1
    return base + extra


HEURISTICS = {
    "zero": h_zero,
    "blocking": h_blocking,
    "blocking_exit": h_blocking_plus_exit,
    "blocking_dependency": h_blocking_dependency,
}


def available_heuristics():
    return list(HEURISTICS)


def get_heuristic(name):
    if name not in HEURISTICS:
        raise ValueError(f"unknown heuristic {name!r}; available: {available_heuristics()}")
    return HEURISTICS[name]
