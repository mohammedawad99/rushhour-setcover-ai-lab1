"""Greedy baseline for Set Cover (cost / new-coverage rule)."""


def greedy_solve(instance):
    """Return (chosen subsets as 0-based indices, total cost as int).

    At each step pick the subset that minimises cost / |new coverage|.
    Ties: more new coverage wins, then lower raw cost, then lower index.
    Raises ValueError if remaining elements cannot be covered.
    """
    uncovered = set(range(instance.m))
    chosen = []
    chosen_set = set()

    while uncovered:
        best_score = None
        best_new_count = None
        best_cost = None
        best_j = None
        for j in range(instance.n):
            if j in chosen_set:
                continue
            new_cov = uncovered.intersection(instance.subset_to_elements[j])
            if not new_cov:
                continue
            new_count = len(new_cov)
            score = instance.costs[j] / new_count
            cost_j = instance.costs[j]
            if best_score is None:
                better = True
            elif score < best_score:
                better = True
            elif score > best_score:
                better = False
            elif new_count > best_new_count:
                better = True
            elif new_count < best_new_count:
                better = False
            elif cost_j < best_cost:
                better = True
            elif cost_j > best_cost:
                better = False
            else:
                better = j < best_j
            if better:
                best_score = score
                best_new_count = new_count
                best_cost = cost_j
                best_j = j
        if best_j is None:
            raise ValueError("remaining elements cannot be covered by any subset")
        chosen.append(best_j)
        chosen_set.add(best_j)
        uncovered.difference_update(instance.subset_to_elements[best_j])

    total = sum(instance.costs[j] for j in chosen)
    return chosen, total


def solution_covers_all(instance, chosen):
    """True if the chosen subsets together cover every element."""
    covered = set()
    for j in chosen:
        covered.update(instance.subset_to_elements[j])
    return covered == set(range(instance.m))


def solution_cost(instance, chosen):
    """Total cost of the chosen subsets, as int."""
    return sum(instance.costs[j] for j in chosen)
