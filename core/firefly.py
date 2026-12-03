from __future__ import annotations

from dataclasses import dataclass
import math
import random
from threading import Event
import time
from typing import Callable

from core.knapsack import KnapsackProblem, OptimizationResult

ProgressCallback = Callable[[int, int, float], None]


@dataclass(frozen=True)
class FireflyConfig:
    population_size: int = 20
    max_iterations: int = 120
    beta0: float = 1.0
    gamma: float = 0.5
    alpha: float = 0.25
    seed: int | None = None


def _clamp(value: float, low: float = -6.0, high: float = 6.0) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _decode_and_repair(
    position: list[float],
    problem: KnapsackProblem,
    rng: random.Random,
    jitter: float,
) -> tuple[list[int], float, int]:
    rand = rng.random
    binary = [1 if rand() < _sigmoid(coord) else 0 for coord in position]
    total_value, total_weight = problem.evaluate(binary)

    if total_weight > problem.capacity or total_weight < int(problem.capacity * 0.94):
        return problem.greedy_repair(
            binary, refill=True, rng=rng, refill_jitter=jitter
        )
    return binary, total_value, total_weight


def _normalized_squared_distance(pos_a: list[float], pos_b: list[float]) -> float:
    n = len(pos_a)
    if n == 0:
        return 0.0
    total = 0.0
    for a, b in zip(pos_a, pos_b):
        diff = a - b
        total += diff * diff
    return total / n


def solve_binary_firefly(
    problem: KnapsackProblem,
    config: FireflyConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> OptimizationResult:
    cfg = config or FireflyConfig()
    start_time = time.perf_counter()

    if problem.n == 0 or problem.capacity <= 0:
        return OptimizationResult(
            algorithm="Binary Firefly Algorithm",
            best_solution=[0] * problem.n,
            best_value=0.0,
            total_weight=0,
            capacity=problem.capacity,
            runtime_ms=(time.perf_counter() - start_time) * 1000.0,
            convergence_history=[0.0],
            iterations_completed=0,
        )

    rng = random.Random(cfg.seed)
    n = problem.n
    capacity = problem.capacity
    pop_size = max(4, int(cfg.population_size))
    max_iterations = max(1, int(cfg.max_iterations))
    beta0 = max(0.05, float(cfg.beta0))
    gamma = max(0.0, float(cfg.gamma))
    base_alpha = max(0.01, float(cfg.alpha))
    report_stride = max(1, max_iterations // 40)
    max_attractors = 2 if n >= 400 else 3

    expected_prob = min(
        0.85, max(0.02, capacity / max(1, problem.total_possible_weight))
    )
    base_logit = math.log(expected_prob / (1.0 - expected_prob))

    positions: list[list[float]] = []
    binaries: list[list[int]] = []
    intensities: list[float] = []
    weights_used: list[int] = []

    for _ in range(pop_size):
        pos = [
            _clamp(base_logit + rng.uniform(-1.8, 1.8))
            for _ in range(n)
        ]
        sol, val, wt = _decode_and_repair(pos, problem, rng, jitter=0.45)
        positions.append(pos)
        binaries.append(sol)
        intensities.append(val)
        weights_used.append(wt)

    best_idx = max(range(pop_size), key=lambda i: (intensities[i], -weights_used[i]))
    best_solution = list(binaries[best_idx])
    best_value = intensities[best_idx]
    best_weight = weights_used[best_idx]

    convergence_history: list[float] = []
    iterations_completed = 0

    for iteration in range(1, max_iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            break

        progress = iteration / max_iterations
        alpha_t = base_alpha * (1.0 - 0.72 * progress)
        repair_jitter = max(0.04, 0.36 * (1.0 - 0.85 * progress))

        order = sorted(
            range(pop_size),
            key=lambda i: (intensities[i], -weights_used[i]),
            reverse=True,
        )

        brightest_idx = order[0]
        brightest_pos = positions[brightest_idx]
        elite_candidate_pos = [
            _clamp(coord + alpha_t * 0.50 * (rng.random() - 0.5))
            for coord in brightest_pos
        ]
        elite_sol, elite_val, elite_wt = _decode_and_repair(
            elite_candidate_pos, problem, rng, jitter=repair_jitter * 0.5
        )
        if elite_val > intensities[brightest_idx]:
            positions[brightest_idx] = [
                _clamp(coord + (0.40 if bit else -0.40))
                for coord, bit in zip(elite_candidate_pos, elite_sol)
            ]
            binaries[brightest_idx] = elite_sol
            intensities[brightest_idx] = elite_val
            weights_used[brightest_idx] = elite_wt
            if elite_val > best_value:
                best_value = elite_val
                best_weight = elite_wt
                best_solution = list(elite_sol)

        snapshot_positions = [list(p) for p in positions]

        for rank in range(1, pop_size):
            i = order[rank]
            pos_i = list(snapshot_positions[i])

            brighter_ranks = order[:rank]
            if len(brighter_ranks) <= max_attractors:
                attractors = brighter_ranks
            else:
                attractors = [brighter_ranks[0]] + rng.sample(
                    brighter_ranks[1:], max_attractors - 1
                )

            for j in attractors:
                pos_j = snapshot_positions[j]
                r_sq = _normalized_squared_distance(pos_i, pos_j)
                beta = beta0 * math.exp(-gamma * r_sq)
                rand = rng.random
                pos_i = [
                    _clamp(xi + beta * (xj - xi) + alpha_t * (rand() - 0.5))
                    for xi, xj in zip(pos_i, pos_j)
                ]

            cand_sol, cand_val, cand_wt = _decode_and_repair(
                pos_i, problem, rng, jitter=repair_jitter
            )
            guided_pos = [
                _clamp(coord + (0.38 if bit else -0.38))
                for coord, bit in zip(pos_i, cand_sol)
            ]

            positions[i] = guided_pos
            binaries[i] = cand_sol
            intensities[i] = cand_val
            weights_used[i] = cand_wt

            if cand_val > best_value:
                best_value = cand_val
                best_weight = cand_wt
                best_solution = list(cand_sol)

        convergence_history.append(best_value)
        iterations_completed = iteration

        if progress_callback is not None and (
            iteration % report_stride == 0 or iteration == max_iterations
        ):
            progress_callback(iteration, max_iterations, best_value)

    if best_weight > capacity:
        best_solution, best_value, best_weight = problem.greedy_repair(
            best_solution, refill=False
        )

    runtime_ms = (time.perf_counter() - start_time) * 1000.0
    return OptimizationResult(
        algorithm="Binary Firefly Algorithm",
        best_solution=best_solution,
        best_value=best_value,
        total_weight=best_weight,
        capacity=capacity,
        runtime_ms=runtime_ms,
        convergence_history=convergence_history or [best_value],
        iterations_completed=iterations_completed,
    )
