"""Genetic Algorithm for Set Cover.

Chromosome: list[int] of length n, with 1 = subset selected, 0 = not.
We repair every chromosome to feasibility before evaluating fitness.
Internally we represent coverage as integer bit masks so the repair
and feasibility checks stay fast on the larger benchmarks.
"""

import math
import random
import statistics
import time


def build_subset_masks(instance):
    """Return (subset_masks, full_mask).

    subset_masks[j] is an int with bit i set when subset j covers
    element i. full_mask has the lowest m bits set.
    """
    subset_masks = [0] * instance.n
    for j, elements in enumerate(instance.subset_to_elements):
        mask = 0
        for elem in elements:
            mask |= 1 << elem
        subset_masks[j] = mask
    full_mask = (1 << instance.m) - 1
    return subset_masks, full_mask


def coverage_mask(chromosome, subset_masks):
    """OR of the masks of all selected subsets."""
    cov = 0
    for j, bit in enumerate(chromosome):
        if bit:
            cov |= subset_masks[j]
    return cov


def covered_elements(instance, chromosome):
    """Set of element indices covered by the selected subsets."""
    covered = set()
    for j, bit in enumerate(chromosome):
        if bit:
            covered.update(instance.subset_to_elements[j])
    return covered


def uncovered_count(instance, chromosome):
    """Number of elements not covered by the selected subsets."""
    return instance.m - len(covered_elements(instance, chromosome))


def chromosome_cost(instance, chromosome):
    """Total cost of selected subsets, as int."""
    return sum(instance.costs[j] for j, bit in enumerate(chromosome) if bit)


def repair_solution(instance, chromosome, rng, subset_masks=None, full_mask=None):
    """Return a feasible copy of `chromosome`.

    Phase 1: greedily add subsets (cost / new-coverage) until all elements
    are covered. Phase 2: drop redundant selections in descending cost
    order. `rng` is accepted for API symmetry but unused here. Mask
    arguments are optional; if not provided they are built from
    `instance` (callers in tight loops should pass them in).
    """
    if subset_masks is None or full_mask is None:
        subset_masks, full_mask = build_subset_masks(instance)

    chrom = list(chromosome)
    coverage = coverage_mask(chrom, subset_masks)

    # Phase 1: greedy add until feasibility
    while coverage != full_mask:
        uncovered_mask = full_mask & ~coverage
        best_j = None
        best_score = None
        best_new_count = None
        best_cost = None
        for j in range(instance.n):
            if chrom[j]:
                continue
            common = subset_masks[j] & uncovered_mask
            if common == 0:
                continue
            new_count = common.bit_count()
            cost_j = instance.costs[j]
            score = cost_j / new_count
            if best_j is None:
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
                best_j = j
                best_score = score
                best_new_count = new_count
                best_cost = cost_j
        if best_j is None:
            break
        chrom[best_j] = 1
        coverage |= subset_masks[best_j]

    # Phase 2: redundancy removal using a per-element coverage counter.
    selected = [j for j, bit in enumerate(chrom) if bit]
    coverage_count = [0] * instance.m
    for j in selected:
        for elem in instance.subset_to_elements[j]:
            coverage_count[elem] += 1

    selected.sort(key=lambda j: -instance.costs[j])
    for j in selected:
        if all(coverage_count[elem] > 1 for elem in instance.subset_to_elements[j]):
            chrom[j] = 0
            for elem in instance.subset_to_elements[j]:
                coverage_count[elem] -= 1

    return chrom


def random_chromosome(instance, rng, initial_probability=0.1, subset_masks=None, full_mask=None):
    """Random 0/1 chromosome, then repaired to feasibility."""
    chrom = [1 if rng.random() < initial_probability else 0 for _ in range(instance.n)]
    return repair_solution(instance, chrom, rng, subset_masks, full_mask)


def fitness(instance, chromosome):
    """Higher is better. Penalises uncovered elements heavily."""
    cost = chromosome_cost(instance, chromosome)
    uncov = uncovered_count(instance, chromosome)
    penalty = uncov * (sum(instance.costs) + 1)
    return 1.0 / (1.0 + cost + penalty)


def tournament_select(population, fitness_values, rng, k=3):
    """Pick `k` random individuals; return a copy of the fittest one."""
    n = len(population)
    indices = rng.sample(range(n), min(k, n))
    best_idx = max(indices, key=lambda i: fitness_values[i])
    return list(population[best_idx])


def uniform_crossover(parent1, parent2, rng):
    """Per-gene uniform crossover. Returns two children."""
    n = len(parent1)
    child1 = [0] * n
    child2 = [0] * n
    for i in range(n):
        if rng.random() < 0.5:
            child1[i] = parent1[i]
            child2[i] = parent2[i]
        else:
            child1[i] = parent2[i]
            child2[i] = parent1[i]
    return child1, child2


def mutate(chromosome, rng, mutation_rate):
    """Bit-flip mutation. Returns a new list."""
    return [bit ^ 1 if rng.random() < mutation_rate else bit for bit in chromosome]


def diversity_hamming(population):
    """Average pairwise Hamming distance, normalised to [0, 1].

    Limited to the first 50 individuals to keep this cheap on large
    populations.
    """
    if not population:
        return 0.0
    sample = population[:50]
    n = len(sample)
    if n < 2:
        return 0.0
    length = len(sample[0])
    if length == 0:
        return 0.0
    total = 0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = sum(1 for a, b in zip(sample[i], sample[j]) if a != b)
            total += d
            pairs += 1
    return total / (pairs * length)


def diversity_entropy(population):
    """Average per-gene binary entropy across the whole population, in [0, 1]."""
    if not population:
        return 0.0
    n = len(population)
    length = len(population[0])
    if length == 0:
        return 0.0
    total_entropy = 0.0
    for j in range(length):
        ones = sum(c[j] for c in population)
        p1 = ones / n
        p0 = 1.0 - p1
        if p0 == 0.0 or p1 == 0.0:
            entropy = 0.0
        else:
            entropy = -p1 * math.log2(p1) - p0 * math.log2(p0)
        total_entropy += entropy
    return total_entropy / length


def run_ga(
    instance,
    population_size,
    generations,
    mutation_rate,
    crossover_rate,
    seed,
    elitism=2,
    tournament_k=3,
    stagnation_limit=None,
):
    """Run a single GA on `instance` and return a result dict.

    The result has keys: best_chromosome, best_cost, generations_run, stats.
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()

    subset_masks, full_mask = build_subset_masks(instance)
    cost_sum_plus_one = sum(instance.costs) + 1

    def fast_fitness(chrom, cost_value):
        # Same formula as fitness(); uses bit-mask coverage for speed.
        cov = coverage_mask(chrom, subset_masks)
        uncov = (full_mask & ~cov).bit_count()
        penalty = uncov * cost_sum_plus_one
        return 1.0 / (1.0 + cost_value + penalty)

    population = [
        random_chromosome(instance, rng, subset_masks=subset_masks, full_mask=full_mask)
        for _ in range(population_size)
    ]

    best_chromosome = None
    best_cost = None
    best_fitness = None
    stagnation = 0
    stats = []
    generations_run = 0

    for gen in range(generations):
        # Population is already feasible: it was repaired at init or after children were created.
        costs = [chromosome_cost(instance, c) for c in population]
        fitness_values = [fast_fitness(c, costs[i]) for i, c in enumerate(population)]

        max_f = max(fitness_values)
        min_f = min(fitness_values)
        avg_f = sum(fitness_values) / len(fitness_values)
        std_f = statistics.pstdev(fitness_values)

        gen_best_idx = fitness_values.index(max_f)
        gen_best_cost = costs[gen_best_idx]
        avg_cost = sum(costs) / len(costs)

        improved = best_fitness is None or max_f > best_fitness
        if improved:
            best_fitness = max_f
            best_chromosome = list(population[gen_best_idx])
            best_cost = gen_best_cost
            stagnation = 0
        else:
            stagnation += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sel_pressure = max_f / avg_f if avg_f > 0 else 0.0
        div_h = diversity_hamming(population)
        div_e = diversity_entropy(population)

        stats.append({
            "generation": gen,
            "best_fitness": max_f,
            "average_fitness": avg_f,
            "worst_fitness": min_f,
            "std_fitness": std_f,
            "best_cost": gen_best_cost,
            "best_cost_so_far": best_cost,
            "average_cost": avg_cost,
            "cumulative_time_ms": elapsed_ms,
            "selection_pressure": sel_pressure,
            "diversity_hamming": div_h,
            "diversity_entropy": div_e,
        })

        generations_run = gen + 1

        if stagnation_limit is not None and stagnation >= stagnation_limit:
            break

        # Elitism: keep top `elitism` chromosomes (already feasible).
        ranked = sorted(range(len(population)), key=lambda i: fitness_values[i], reverse=True)
        new_pop = [list(population[i]) for i in ranked[:elitism]]

        while len(new_pop) < population_size:
            p1 = tournament_select(population, fitness_values, rng, k=tournament_k)
            p2 = tournament_select(population, fitness_values, rng, k=tournament_k)
            if rng.random() < crossover_rate:
                c1, c2 = uniform_crossover(p1, p2, rng)
            else:
                c1, c2 = list(p1), list(p2)
            c1 = mutate(c1, rng, mutation_rate)
            c2 = mutate(c2, rng, mutation_rate)
            # Repair offspring before they enter the population.
            c1 = repair_solution(instance, c1, rng, subset_masks=subset_masks, full_mask=full_mask)
            new_pop.append(c1)
            if len(new_pop) < population_size:
                c2 = repair_solution(instance, c2, rng, subset_masks=subset_masks, full_mask=full_mask)
                new_pop.append(c2)

        population = new_pop

    return {
        "best_chromosome": best_chromosome,
        "best_cost": best_cost,
        "generations_run": generations_run,
        "stats": stats,
    }
