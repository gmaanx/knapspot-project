from __future__ import annotations

from dataclasses import dataclass
import random
from threading import Event
import time
from typing import Callable

from core.knapsack import KnapsackProblem, OptimizationResult

ProgressCallback = Callable[[int, int, float], None]


@dataclass(frozen=True)
class LocalBeamConfig:
    """Bộ siêu tham số cấu hình cho thuật toán Local Beam Search."""

    beam_width: int = 8
    max_iterations: int = 200
    stagnation_limit: int = 15
    seed: int | None = None
    max_nfe: int | None = None


@dataclass
class _BeamState:
    solution: list[int]
    value: float
    weight: int
    signature: bytes


def _build_state(solution: list[int], value: float, weight: int) -> _BeamState:
    return _BeamState(
        solution=solution,
        value=value,
        weight=weight,
        signature=bytes(solution),
    )


def _hamming_distance_sampled(
    sig_a: bytes,
    sig_b: bytes,
    stride: int,
) -> int:
    dist = 0
    for idx in range(0, len(sig_a), stride):
        if sig_a[idx] != sig_b[idx]:
            dist += 1
    return dist


def _beam_diversity_normalized(beam: list[_BeamState], stride: int) -> float:
    """Độ phân tán Hamming trung bình chuẩn hóa trong [0, 1] của chùm tia so với nhánh dẫn đầu."""
    if len(beam) <= 1 or not beam[0].signature:
        return 0.0
    leader = beam[0].signature
    n_sampled = max(1, len(range(0, len(leader), stride)))
    acc = 0.0
    for st in beam[1:]:
        acc += _hamming_distance_sampled(st.signature, leader, stride) / n_sampled
    return acc / (len(beam) - 1)


def _generate_neighbors_counted(
    state: _BeamState,
    problem: KnapsackProblem,
    rng: random.Random,
    sample_budget: int,
    max_evals: int | None = None,
) -> tuple[list[_BeamState], int]:
    """Sinh láng giềng chùm tia với đánh giá vi phân O(1) (tuyến tính) hoặc tập hợp (phi tuyến)."""
    if max_evals is not None and max_evals <= 0:
        return [], 0
    capacity = problem.capacity
    weights = problem.weights
    values = problem.values
    sol = state.solution
    base_val = state.value
    base_wt = state.weight
    is_linear = problem.is_linear_separable

    selected = [idx for idx, bit in enumerate(sol) if bit]
    unselected = [idx for idx, bit in enumerate(sol) if not bit]

    move_candidates: list[tuple[float, int, tuple[int, ...], tuple[int, ...]]] = []
    evals_used = 0

    add_trials = min(len(unselected), max(10, sample_budget // 2))
    if add_trials > 0:
        sampled_add = (
            unselected
            if add_trials == len(unselected)
            else rng.sample(unselected, add_trials)
        )
        for idx in sampled_add:
            if max_evals is not None and evals_used >= max_evals:
                break
            new_wt = base_wt + weights[idx]
            if new_wt <= capacity:
                if is_linear:
                    evals_used += 1
                move_candidates.append(
                    (base_val + values[idx], new_wt, (idx,), ())
                )

    swap_trials = max(14, sample_budget)
    if selected and unselected and (max_evals is None or evals_used < max_evals):
        sel_len = len(selected)
        unsel_len = len(unselected)
        randrange = rng.randrange
        for _ in range(swap_trials):
            if max_evals is not None and evals_used >= max_evals:
                break
            out_idx = selected[randrange(sel_len)]
            in_idx = unselected[randrange(unsel_len)]
            new_wt = base_wt - weights[out_idx] + weights[in_idx]
            if new_wt <= capacity:
                if is_linear:
                    evals_used += 1
                new_val = base_val - values[out_idx] + values[in_idx]
                add_tuple: tuple[int, ...] = (in_idx,)
                slack = capacity - new_wt
                if slack > 0 and unsel_len > 1:
                    extra_idx = unselected[randrange(unsel_len)]
                    if extra_idx != in_idx and weights[extra_idx] <= slack:
                        new_wt += weights[extra_idx]
                        new_val += values[extra_idx]
                        add_tuple = (in_idx, extra_idx)
                move_candidates.append((new_val, new_wt, add_tuple, (out_idx,)))

    if selected and (max_evals is None or evals_used < max_evals):
        drop_trials = min(len(selected), 3)
        for out_idx in rng.sample(selected, drop_trials):
            if max_evals is not None and evals_used >= max_evals:
                break
            if is_linear:
                evals_used += 1
            move_candidates.append(
                (
                    base_val - values[out_idx],
                    base_wt - weights[out_idx],
                    (),
                    (out_idx,),
                )
            )

    move_candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    keep_limit = max(6, min(14, sample_budget // 3))
    neighbors: list[_BeamState] = []
    for new_val, new_wt, adds, drops in move_candidates[:keep_limit]:
        if not is_linear and max_evals is not None and evals_used >= max_evals:
            break
        candidate = list(sol)
        for idx in drops:
            candidate[idx] = 0
        for idx in adds:
            candidate[idx] = 1
        if not is_linear:
            evals_used += 1
            if not problem.is_feasible(candidate):
                continue
            new_val, new_wt = problem.evaluate(candidate)
        neighbors.append(_build_state(candidate, new_val, new_wt))

    if evals_used == 0 and (max_evals is None or max_evals > 0):
        evals_used = 1
    return neighbors, evals_used


def _generate_neighbors(
    state: _BeamState,
    problem: KnapsackProblem,
    rng: random.Random,
    sample_budget: int,
) -> list[_BeamState]:
    neighbors, _ = _generate_neighbors_counted(state, problem, rng, sample_budget)
    return neighbors


def _perturb_state(
    state: _BeamState,
    problem: KnapsackProblem,
    rng: random.Random,
) -> _BeamState:
    candidate = list(state.solution)
    selected = [idx for idx, bit in enumerate(candidate) if bit]
    unselected = [idx for idx, bit in enumerate(candidate) if not bit]

    drop_count = max(1, min(len(selected), max(2, int(len(selected) * 0.25))))
    for idx in rng.sample(selected, drop_count) if selected else []:
        candidate[idx] = 0

    add_count = max(1, min(len(unselected), max(3, int(problem.n * 0.04))))
    for idx in rng.sample(unselected, add_count) if unselected else []:
        candidate[idx] = 1

    repaired, val, wt = problem.greedy_repair(
        candidate, refill=True, rng=rng, refill_jitter=0.40
    )
    return _build_state(repaired, val, wt)


def solve_local_beam(
    problem: KnapsackProblem,
    config: LocalBeamConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> OptimizationResult:
    """Giải bài toán 0/1 Knapsack bằng Local Beam Search kèm bộ đếm NFE và độ phân tán chùm tia."""
    cfg = config or LocalBeamConfig()
    start_time = time.perf_counter()

    if problem.n == 0 or problem.capacity <= 0:
        return OptimizationResult(
            algorithm="Local Beam Search",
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
    beam_width = max(1, int(cfg.beam_width))
    max_iterations = max(1, int(cfg.max_iterations))
    if cfg.max_nfe is not None and cfg.max_nfe > 0:
        max_iterations = max(max_iterations, int(cfg.max_nfe))
    stagnation_limit = max(3, int(cfg.stagnation_limit))
    sample_budget = problem.n if problem.n <= 48 else max(32, min(64, problem.n // 6))
    distance_stride = max(1, problem.n // 64)
    report_stride = max(1, min(200, max_iterations) // 40)

    beam: list[_BeamState] = []
    seen_initial: set[bytes] = set()
    nfe = 0
    for slot in range(beam_width * 3):
        if len(beam) >= beam_width:
            break
        if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
            break
        fill = 0.35 + 0.45 * ((slot % max(1, beam_width)) / max(1, beam_width))
        sol, val, wt = problem.random_feasible_solution(rng, fill_ratio=fill)
        nfe += 1
        sig = bytes(sol)
        if sig not in seen_initial:
            seen_initial.add(sig)
            beam.append(_build_state(sol, val, wt))

    if not beam:
        sol, val, wt = problem.random_feasible_solution(rng)
        nfe += 1
        beam.append(_build_state(sol, val, wt))

    beam.sort(key=lambda s: (s.value, -s.weight), reverse=True)
    best_state = beam[0]

    diversity_slots = 0 if beam_width <= 2 else max(1, beam_width // 4)
    elite_slots = beam_width - diversity_slots

    convergence_history: list[float] = []
    nfe_history: list[int] = []
    time_history_ms: list[float] = []
    diversity_history: list[float] = []
    stagnation_counter = 0
    iterations_completed = 0

    for iteration in range(1, max_iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
            break

        pool: dict[bytes, _BeamState] = {state.signature: state for state in beam}
        for state in beam:
            if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
                break
            rem_nfe = None if cfg.max_nfe is None else max(0, cfg.max_nfe - nfe)
            neighbors, evals = _generate_neighbors_counted(
                state, problem, rng, sample_budget, max_evals=rem_nfe
            )
            nfe += evals
            for neighbor in neighbors:
                if neighbor.signature not in pool:
                    pool[neighbor.signature] = neighbor

        ranked = sorted(
            pool.values(),
            key=lambda s: (s.value, -s.weight),
            reverse=True,
        )

        next_beam = ranked[:elite_slots]
        remaining = ranked[elite_slots:]

        if diversity_slots > 0 and remaining:
            leader_sig = next_beam[0].signature
            candidate_window = remaining[: min(len(remaining), beam_width * 5)]
            diverse_ranked = sorted(
                candidate_window,
                key=lambda s: (
                    s.value
                    * (
                        1.0
                        + 0.08
                        * _hamming_distance_sampled(
                            s.signature, leader_sig, distance_stride
                        )
                    )
                ),
                reverse=True,
            )
            next_beam.extend(diverse_ranked[:diversity_slots])

        beam = next_beam

        if beam[0].value > best_state.value + 1e-9:
            best_state = beam[0]
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        if stagnation_counter >= stagnation_limit and beam_width > 1:
            preserve_count = max(1, beam_width // 2)
            refreshed = list(beam[:preserve_count])
            seen_sigs = {s.signature for s in refreshed}
            for idx in range(preserve_count, len(beam)):
                if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
                    refreshed.append(beam[idx])
                    continue
                perturbed = _perturb_state(beam[idx], problem, rng)
                nfe += 1
                if perturbed.signature not in seen_sigs:
                    seen_sigs.add(perturbed.signature)
                    refreshed.append(perturbed)
                elif cfg.max_nfe is None or nfe < cfg.max_nfe:
                    sol, val, wt = problem.random_feasible_solution(rng)
                    nfe += 1
                    refreshed.append(_build_state(sol, val, wt))
                else:
                    refreshed.append(perturbed)
            beam = refreshed
            stagnation_counter = 0

        convergence_history.append(best_state.value)
        nfe_history.append(nfe)
        time_history_ms.append((time.perf_counter() - start_time) * 1000.0)
        diversity_history.append(_beam_diversity_normalized(beam, distance_stride))
        iterations_completed = iteration

        if progress_callback is not None and (
            iteration % report_stride == 0 or iteration == max_iterations
        ):
            progress_callback(iteration, max_iterations, best_state.value)

    best_solution = list(best_state.solution)
    best_value = best_state.value
    best_weight = best_state.weight
    if not problem.is_feasible(best_solution):
        best_solution, best_value, best_weight = problem.greedy_repair(
            best_solution, refill=False
        )
        nfe += 1

    runtime_ms = (time.perf_counter() - start_time) * 1000.0
    return OptimizationResult(
        algorithm="Local Beam Search",
        best_solution=best_solution,
        best_value=best_value,
        total_weight=best_weight,
        capacity=problem.capacity,
        runtime_ms=runtime_ms,
        convergence_history=convergence_history or [best_value],
        iterations_completed=iterations_completed,
        nfe=nfe,
        nfe_history=nfe_history,
        time_history_ms=time_history_ms,
        diversity_history=diversity_history,
    )
