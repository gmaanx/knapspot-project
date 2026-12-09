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
class SimulatedAnnealingConfig:
    """Bộ siêu tham số cấu hình cho thuật toán Simulated Annealing."""

    initial_temp: float = 1000.0
    cooling_rate: float = 0.992
    min_temp: float = 1e-3
    max_iterations: int = 800
    seed: int | None = None
    max_nfe: int | None = None
    adaptive_temp: bool = False


def estimate_adaptive_initial_temp(
    problem: KnapsackProblem,
    target_acceptance: float = 0.80,
    sample_transitions: int = 64,
    seed: int | None = 42,
) -> float:
    """Ước lượng tham số nhiệt độ đầu thích nghi T0* = -mean(|Delta_-|) / ln(p0) bất biến theo thang đo (Ben-Ameur, 2004)."""
    if problem.n == 0 or problem.capacity <= 0:
        return 1.0
    p0 = min(0.95, max(0.05, float(target_acceptance)))
    rng = random.Random(42 if seed is None else int(seed) + 7919)
    sol, val, wt = problem.random_feasible_solution(rng, fill_ratio=0.85)
    cur_sol = list(sol)
    cur_fit = problem.fitness_with_penalty(cur_sol)
    selected = [i for i, b in enumerate(cur_sol) if b]

    uphill_deltas: list[float] = []
    n = problem.n
    cap = problem.capacity
    weights = problem.weights
    values = problem.values
    is_linear = problem.is_linear_separable
    pen = problem.penalty_factor

    for _ in range(max(16, int(sample_transitions))):
        flip_idx = rng.randrange(n)
        was_sel = cur_sol[flip_idx] == 1
        drop_idx = -1
        if not was_sel and wt + weights[flip_idx] > cap and selected:
            drop_idx = rng.choice(selected)

        if is_linear:
            if was_sel:
                c_wt = wt - weights[flip_idx]
                c_val = val - values[flip_idx]
            else:
                c_wt = wt + weights[flip_idx]
                c_val = val + values[flip_idx]
                if drop_idx != -1:
                    c_wt -= weights[drop_idx]
                    c_val -= values[drop_idx]
            c_fit = c_val if c_wt <= cap else (c_val - pen * (c_wt - cap))
        else:
            cand = list(cur_sol)
            cand[flip_idx] = 0 if was_sel else 1
            if drop_idx != -1:
                cand[drop_idx] = 0
            c_fit = problem.fitness_with_penalty(cand)

        diff = c_fit - cur_fit
        if diff < -1e-9:
            uphill_deltas.append(-diff)

    mean_barrier = (
        (sum(uphill_deltas) / len(uphill_deltas))
        if uphill_deltas
        else (sum(values) / max(1, n))
    )
    t0 = -mean_barrier / math.log(p0)
    return max(1.0, round(float(t0), 2))


def _normalized_hamming(sol_a: list[int], sol_b: list[int], stride: int) -> float:
    n = len(sol_a)
    if n == 0:
        return 0.0
    sampled = 0
    diff = 0
    for idx in range(0, n, stride):
        sampled += 1
        if sol_a[idx] != sol_b[idx]:
            diff += 1
    return diff / max(1, sampled)


def solve_simulated_annealing(
    problem: KnapsackProblem,
    config: SimulatedAnnealingConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> OptimizationResult:
    """Giải bài toán 0/1 Knapsack bằng Simulated Annealing với đánh giá vi phân O(1)."""
    cfg = config or SimulatedAnnealingConfig()
    start_time = time.perf_counter()

    if problem.n == 0 or problem.capacity <= 0:
        return OptimizationResult(
            algorithm="Simulated Annealing",
            best_solution=[0] * problem.n,
            best_value=0.0,
            total_weight=0,
            capacity=problem.capacity,
            runtime_ms=(time.perf_counter() - start_time) * 1000.0,
            convergence_history=[0.0],
            iterations_completed=0,
            nfe=0,
        )

    rng = random.Random(cfg.seed)
    n = problem.n
    capacity = problem.capacity
    weights = problem.weights
    values = problem.values
    penalty_factor = problem.penalty_factor
    is_linear = problem.is_linear_separable
    max_iters = max(1, int(cfg.max_iterations))
    if cfg.max_nfe is not None and cfg.max_nfe > 1:
        max_iters = max(1, int(cfg.max_nfe) - 1)
    stride = max(1, n // 64)

    current_solution, current_value, current_weight = problem.random_feasible_solution(rng)
    current_solution = list(current_solution)
    current_fitness = (
        current_value
        if (is_linear and current_weight <= capacity)
        else problem.fitness_with_penalty(current_solution)
    )
    nfe = 1

    best_solution = list(current_solution)
    best_value = current_value
    best_weight = current_weight

    # Duy trì danh sách chỉ số đang chọn để lấy mẫu hoán đổi nhanh khi vượt sức chứa W
    selected_set: set[int] = {i for i, b in enumerate(current_solution) if b}

    mean_item_val = sum(values) / max(1, n)
    if cfg.adaptive_temp:
        temperature = estimate_adaptive_initial_temp(
            problem, target_acceptance=0.80, seed=cfg.seed
        )
    elif mean_item_val > float(cfg.initial_temp) * 2.0:
        # Tự động kích hoạt ước lượng nhiệt độ thích nghi khi dữ liệu có thang giá trị lớn (ví dụ Pisinger Large-Weight)
        temperature = max(
            float(cfg.initial_temp),
            estimate_adaptive_initial_temp(
                problem, target_acceptance=0.80, seed=cfg.seed
            ),
        )
    else:
        temperature = float(cfg.initial_temp)
    convergence_history: list[float] = []
    nfe_history: list[int] = []
    time_history_ms: list[float] = []
    diversity_history: list[float] = []
    temperature_history: list[float] = []
    iterations_completed = 0

    for iteration in range(1, max_iters + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
            break

        iterations_completed = iteration
        flip_idx = rng.randrange(n)
        was_selected = current_solution[flip_idx] == 1
        drop_idx = -1

        if not was_selected and current_weight + weights[flip_idx] > capacity:
            if selected_set:
                # Chỉ hoán đổi tháo bớt 1 phần tử khi việc thêm mới thực sự vượt sức chứa W
                drop_idx = rng.choice(tuple(selected_set))

        if is_linear:
            # Đánh giá láng giềng vi phân O(1) thay vì quét lại toàn bộ N phần tử
            if was_selected:
                cand_weight = current_weight - weights[flip_idx]
                cand_value = current_value - values[flip_idx]
            else:
                cand_weight = current_weight + weights[flip_idx]
                cand_value = current_value + values[flip_idx]
                if drop_idx != -1:
                    cand_weight -= weights[drop_idx]
                    cand_value -= values[drop_idx]

            cand_fitness = (
                cand_value
                if cand_weight <= capacity
                else cand_value - penalty_factor * (cand_weight - capacity)
            )
            candidate = None
            cand_feasible = cand_weight <= capacity
        else:
            candidate = list(current_solution)
            candidate[flip_idx] = 0 if was_selected else 1
            if drop_idx != -1:
                candidate[drop_idx] = 0
            cand_value, cand_weight = problem.evaluate(candidate)
            cand_fitness = problem.fitness_with_penalty(candidate)
            cand_feasible = problem.is_feasible(candidate)

        nfe += 1
        delta = cand_fitness - current_fitness

        if delta >= 0.0:
            accept = True
        else:
            accept_prob = math.exp(max(-700.0, delta / max(temperature, 1e-12)))
            accept = rng.random() < accept_prob

        if accept:
            if candidate is not None:
                current_solution = candidate
                selected_set = {i for i, b in enumerate(current_solution) if b}
            else:
                if was_selected:
                    current_solution[flip_idx] = 0
                    selected_set.discard(flip_idx)
                else:
                    current_solution[flip_idx] = 1
                    selected_set.add(flip_idx)
                    if drop_idx != -1:
                        current_solution[drop_idx] = 0
                        selected_set.discard(drop_idx)

            current_value = cand_value
            current_weight = cand_weight
            current_fitness = cand_fitness

            if cand_feasible and current_value > best_value:
                best_solution = list(current_solution)
                best_value = current_value
                best_weight = current_weight

        temperature_history.append(temperature)
        temperature = max(cfg.min_temp, temperature * cfg.cooling_rate)
        convergence_history.append(best_value)
        nfe_history.append(nfe)
        time_history_ms.append((time.perf_counter() - start_time) * 1000.0)
        diversity_history.append(
            _normalized_hamming(current_solution, best_solution, stride)
        )

        if progress_callback is not None:
            progress_callback(iteration, max_iters, best_value)

    if not problem.is_feasible(best_solution):
        best_solution, best_value, best_weight = problem.greedy_repair(
            best_solution, refill=True, rng=rng
        )
        nfe += 1

    return OptimizationResult(
        algorithm="Simulated Annealing",
        best_solution=best_solution,
        best_value=best_value,
        total_weight=best_weight,
        capacity=capacity,
        runtime_ms=(time.perf_counter() - start_time) * 1000.0,
        convergence_history=convergence_history or [best_value],
        iterations_completed=iterations_completed,
        nfe=nfe,
        nfe_history=nfe_history,
        time_history_ms=time_history_ms,
        diversity_history=diversity_history,
        temperature_history=temperature_history,
    )
