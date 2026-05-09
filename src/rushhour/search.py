"""BFS and A* for Rush Hour with a per-call timeout."""

import heapq
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class SearchResult:
    """Outcome of a single search run."""

    success: bool
    moves: list
    nodes_expanded: int
    max_frontier_size: int
    elapsed_ms: float
    depth: int
    failure_reason: str = None
    min_search_depth: int = 0
    avg_search_depth: float = 0.0
    max_search_depth: int = 0
    heuristic_calls: int = 0
    avg_heuristic_value: float = 0.0


def _check_timeout(timeout_seconds):
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool):
        raise ValueError("timeout_seconds must be a number")
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")


def _reconstruct_path(parents, end_key):
    """Walk parent pointers from end_key back to the root."""
    moves = []
    cur = end_key
    while True:
        parent_key, parent_move = parents[cur]
        if parent_key is None:
            break
        moves.append(parent_move)
        cur = parent_key
    moves.reverse()
    return moves


def bfs(start, timeout_seconds):
    """Breadth-first search; ends when a popped state has an exit move."""
    _check_timeout(timeout_seconds)
    t0 = time.perf_counter()
    deadline = t0 + float(timeout_seconds)

    start_key = start.to_string()
    queue = deque([start_key])
    boards = {start_key: start}
    parents = {start_key: (None, None)}
    visited = {start_key}
    depths = {start_key: 0}

    nodes_expanded = 0
    max_frontier_size = 1
    sum_depth = 0
    min_depth = None
    max_depth = 0

    def make_result(success, moves, failure):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_d = sum_depth / nodes_expanded if nodes_expanded else 0.0
        return SearchResult(
            success=success,
            moves=moves,
            nodes_expanded=nodes_expanded,
            max_frontier_size=max_frontier_size,
            elapsed_ms=elapsed_ms,
            depth=len(moves) if success else 0,
            failure_reason=failure,
            min_search_depth=(min_depth if min_depth is not None else 0),
            avg_search_depth=avg_d,
            max_search_depth=max_depth,
        )

    while queue:
        if time.perf_counter() >= deadline:
            return make_result(False, [], "timeout")

        current_key = queue.popleft()
        current_board = boards[current_key]
        current_depth = depths[current_key]
        nodes_expanded += 1
        sum_depth += current_depth
        if min_depth is None or current_depth < min_depth:
            min_depth = current_depth
        if current_depth > max_depth:
            max_depth = current_depth

        em = current_board.exit_move()
        if em is not None:
            moves = _reconstruct_path(parents, current_key)
            moves.append(em)
            return make_result(True, moves, None)

        for mv in current_board.legal_moves():
            if mv.is_exit:
                continue
            if time.perf_counter() >= deadline:
                return make_result(False, [], "timeout")
            child = current_board.apply_move(mv)
            child_key = child.to_string()
            if child_key in visited:
                continue
            visited.add(child_key)
            boards[child_key] = child
            parents[child_key] = (current_key, mv)
            depths[child_key] = current_depth + 1
            queue.append(child_key)
            if len(queue) > max_frontier_size:
                max_frontier_size = len(queue)

    return make_result(False, [], "no_solution")


def astar(start, heuristic, timeout_seconds):
    """A* with a closed set; priority tuple is (f, h, counter, key)."""
    _check_timeout(timeout_seconds)
    t0 = time.perf_counter()
    deadline = t0 + float(timeout_seconds)

    start_key = start.to_string()

    h_calls = 0
    h_sum = 0.0

    h0 = heuristic(start)
    h_calls += 1
    h_sum += h0

    counter = 0
    heap = [(h0, h0, counter, start_key)]
    counter += 1

    g_scores = {start_key: 0}
    parents = {start_key: (None, None)}
    boards = {start_key: start}
    closed = set()

    nodes_expanded = 0
    max_frontier_size = 1
    sum_depth = 0
    min_depth = None
    max_depth = 0

    def make_result(success, moves, failure):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_d = sum_depth / nodes_expanded if nodes_expanded else 0.0
        avg_h = h_sum / h_calls if h_calls else 0.0
        return SearchResult(
            success=success,
            moves=moves,
            nodes_expanded=nodes_expanded,
            max_frontier_size=max_frontier_size,
            elapsed_ms=elapsed_ms,
            depth=len(moves) if success else 0,
            failure_reason=failure,
            min_search_depth=(min_depth if min_depth is not None else 0),
            avg_search_depth=avg_d,
            max_search_depth=max_depth,
            heuristic_calls=h_calls,
            avg_heuristic_value=avg_h,
        )

    while heap:
        if time.perf_counter() >= deadline:
            return make_result(False, [], "timeout")

        _f, _h, _c, key = heapq.heappop(heap)
        if key in closed:
            continue
        closed.add(key)
        current_board = boards[key]
        current_g = g_scores[key]
        nodes_expanded += 1
        sum_depth += current_g
        if min_depth is None or current_g < min_depth:
            min_depth = current_g
        if current_g > max_depth:
            max_depth = current_g

        em = current_board.exit_move()
        if em is not None:
            moves = _reconstruct_path(parents, key)
            moves.append(em)
            return make_result(True, moves, None)

        for mv in current_board.legal_moves():
            if mv.is_exit:
                continue
            if time.perf_counter() >= deadline:
                return make_result(False, [], "timeout")

            child = current_board.apply_move(mv)
            child_key = child.to_string()
            tentative_g = current_g + 1
            if child_key in g_scores and tentative_g >= g_scores[child_key]:
                continue

            g_scores[child_key] = tentative_g
            parents[child_key] = (key, mv)
            boards[child_key] = child

            h_val = heuristic(child)
            h_calls += 1
            h_sum += h_val

            f_val = tentative_g + h_val
            heapq.heappush(heap, (f_val, h_val, counter, child_key))
            counter += 1
            if len(heap) > max_frontier_size:
                max_frontier_size = len(heap)

    return make_result(False, [], "no_solution")
