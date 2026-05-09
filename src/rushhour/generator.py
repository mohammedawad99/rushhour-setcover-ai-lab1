"""Simple Rush Hour puzzle generator.

We start from one of the given valid puzzles, take a few random
non-exit moves to reach a new state, check a small set of
"non-trivial puzzle" constraints, and verify with BFS that the
state's shortest solution equals the requested depth.
"""

from .board import BOARD_SIZE, EMPTY_CELL, EXIT_ROW, RED_CAR, Board
from .search import bfs


def direct_blockers(board):
    """Distinct vehicles directly between X and the right exit."""
    x = board.get_vehicle(RED_CAR)
    c_max = x.cells[-1][1]
    grid = board.occupancy_grid()
    seen = set()
    out = []
    for c in range(c_max + 1, BOARD_SIZE):
        ch = grid[EXIT_ROW][c]
        if ch != EMPTY_CELL and ch != RED_CAR and ch not in seen:
            seen.add(ch)
            out.append(ch)
    return out


def vertical_exit_blockers(board):
    """Direct blockers that are vertical vehicles."""
    return [n for n in direct_blockers(board)
            if board.get_vehicle(n).orientation == "V"]


def has_blocking_dependency(board):
    """True if some vertical exit blocker is stuck between two
    immediate obstacles (a neighbor cell or the board boundary).
    """
    grid = board.occupancy_grid()
    for name in vertical_exit_blockers(board):
        v = board.get_vehicle(name)
        r_min, r_max = v.cells[0][0], v.cells[-1][0]
        c = v.cells[0][1]
        up_blocked = (r_min == 0) or (grid[r_min - 1][c] != EMPTY_CELL)
        down_blocked = (r_max == BOARD_SIZE - 1) or (grid[r_max + 1][c] != EMPTY_CELL)
        if up_blocked and down_blocked:
            return True
    return False


def is_not_too_sparse(board):
    """True if the board has at least 12 occupied cells."""
    return sum(1 for ch in board.to_string() if ch != EMPTY_CELL) >= 12


def satisfies_generator_constraints(board):
    """Apply the assignment-style constraints for a non-trivial puzzle."""
    # Board.from_string already enforces X horizontal on row 2.
    if not direct_blockers(board):
        return False
    n_vert = len(vertical_exit_blockers(board))
    if n_vert < 1 or n_vert > 3:
        return False
    if not is_not_too_sparse(board):
        return False
    if not has_blocking_dependency(board):
        return False
    return True


def random_walk_board(start, steps, rng):
    """Apply random legal non-exit moves; stop early if no moves are available."""
    board = start
    for _ in range(steps):
        moves = [m for m in board.legal_moves() if not m.is_exit]
        if not moves:
            break
        board = board.apply_move(rng.choice(moves))
    return board


def generate_puzzles(
    seed_puzzles,
    target_depth,
    count,
    rng,
    bfs_timeout,
    max_attempts,
    walk_multiplier=3,
):
    """Generate puzzles whose BFS solution depth equals target_depth.

    Returns a list of (puzzle_string, verified_depth, attempts_used).
    Stops at `count` accepted puzzles or `max_attempts` total attempts.
    """
    accepted = []
    accepted_set = set()
    attempts = 0
    while len(accepted) < count and attempts < max_attempts:
        attempts += 1
        seed = rng.choice(seed_puzzles)
        try:
            start = Board.from_string(seed)
        except ValueError:
            continue
        steps = max(1, target_depth * walk_multiplier + rng.randint(-2, 2))
        candidate = random_walk_board(start, steps, rng)
        cs = candidate.to_string()
        if cs in accepted_set:
            continue
        if not satisfies_generator_constraints(candidate):
            continue
        result = bfs(candidate, bfs_timeout)
        if not result.success or result.depth != target_depth:
            continue
        accepted.append((cs, result.depth, attempts))
        accepted_set.add(cs)
    return accepted
