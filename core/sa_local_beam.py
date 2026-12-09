from __future__ import annotations

from dataclasses import dataclass
import math
import random
from threading import Event
import time
from typing import Callable

from core.knapsack import KnapsackProblem, OptimizationResult
from core.local_beam import (
    LocalBeamConfig,
    _BeamState,
    _beam_diversity_normalized,
    _build_state,
    _generate_neighbors_counted,
    _hamming_distance_sampled,
    _perturb_state,
)
from core.simulated_annealing import (
    SimulatedAnnealingConfig,
    estimate_adaptive_initial_temp,
)

ProgressCallback = Callable[[int, int, float], None]


@dataclass(frozen=True)
class SALocalBeamConfig:
    """Cấu hình thuật toán kết hợp không tách rời SA + Local Beam."""

    beam_width: int = 8
    max_iterations: int = 180
    initial_temp: float = 800.0
    cooling_rate: float = 0.982
    min_temp: float = 1e-3
    sa_steps_per_beam: int = 4
    stagnation_limit: int = 14
    seed: int | None = None
    max_nfe: int | None = None
    adaptive_temp: bool = False

    @classmethod
    def from_components(
        cls,
        sa_cfg: SimulatedAnnealingConfig,
        beam_cfg: LocalBeamConfig,
        sa_steps_per_beam: int = 4,
    ) -> "SALocalBeamConfig":
        return cls(
            beam_width=beam_cfg.beam_width,
            max_iterations=beam_cfg.max_iterations,
            initial_temp=sa_cfg.initial_temp,
            cooling_rate=sa_cfg.cooling_rate,
            min_temp=sa_cfg.min_temp,
            sa_steps_per_beam=sa_steps_per_beam,
            stagnation_limit=beam_cfg.stagnation_limit,
            seed=sa_cfg.seed if sa_cfg.seed is not None else beam_cfg.seed,
            max_nfe=beam_cfg.max_nfe or sa_cfg.max_nfe,
        )


def _metropolis_step(
    state: _BeamState,
    problem: KnapsackProblem,
    temperature: float,
    steps: int,
    rng: random.Random,
) -> tuple[_BeamState, int]:
    """Thực hiện chuỗi bước nhảy Metropolis vi phân O(1) ngay trên một nhánh của chùm tia."""
    n = problem.n
    capacity = problem.capacity
    weights = problem.weights
    values = problem.values
    penalty_factor = problem.penalty_factor
    is_linear = problem.is_linear_separable

    cur_sol = list(state.solution)
    cur_val = state.value
    cur_wt = state.weight
    cur_fit = (
        cur_val
        if (is_linear and cur_wt <= capacity)
        else problem.fitness_with_penalty(cur_sol)
    )

    best_sol = list(cur_sol)
    best_val = cur_val
    best_wt = cur_wt
    evals = 0

    temp = max(temperature, 1e-12)
    for _ in range(steps):
        flip_idx = rng.randrange(n)
        was_selected = cur_sol[flip_idx] == 1
        drop_idx = -1

        if not was_selected and cur_wt + weights[flip_idx] > capacity:
            selected_others = [
                i for i, bit in enumerate(cur_sol) if bit == 1 and i != flip_idx
            ]
            if selected_others:
                drop_idx = rng.choice(selected_others)

        if is_linear:
            if was_selected:
                cand_wt = cur_wt - weights[flip_idx]
                cand_val = cur_val - values[flip_idx]
            else:
                cand_wt = cur_wt + weights[flip_idx]
                cand_val = cur_val + values[flip_idx]
                if drop_idx != -1:
                    cand_wt -= weights[drop_idx]
                    cand_val -= values[drop_idx]
            cand_fit = (
                cand_val
                if cand_wt <= capacity
                else cand_val - penalty_factor * (cand_wt - capacity)
            )
            cand = None
            cand_feasible = cand_wt <= capacity
        else:
            cand = list(cur_sol)
            cand[flip_idx] = 0 if was_selected else 1
            if drop_idx != -1:
                cand[drop_idx] = 0
            cand_val, cand_wt = problem.evaluate(cand)
            cand_fit = problem.fitness_with_penalty(cand)
            cand_feasible = problem.is_feasible(cand)

        evals += 1
        delta = cand_fit - cur_fit
        if delta >= 0.0 or rng.random() < math.exp(max(-700.0, delta / temp)):
            if cand is not None:
                cur_sol = cand
            else:
                cur_sol[flip_idx] = 0 if was_selected else 1
                if drop_idx != -1:
                    cur_sol[drop_idx] = 0
            cur_val = cand_val
            cur_wt = cand_wt
            cur_fit = cand_fit
            if cand_feasible and cur_val > best_val:
                best_sol = list(cur_sol)
                best_val = cur_val
                best_wt = cur_wt

    cur_ok = (cur_wt <= capacity) if is_linear else problem.is_feasible(cur_sol)
    if cur_ok and cur_val >= best_val - max(1.0, 0.02 * temp):
        return _build_state(cur_sol, cur_val, cur_wt), evals

    if not cur_ok and evals < steps:
        rep_sol, rep_val, rep_wt = problem.greedy_repair(
            cur_sol, refill=True, rng=rng, refill_jitter=0.25
        )
        evals += 1
        if rep_val > best_val:
            return _build_state(rep_sol, rep_val, rep_wt), evals

    return _build_state(best_sol, best_val, best_wt), evals


def solve_sa_local_beam(
    problem: KnapsackProblem,
    config: SALocalBeamConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> OptimizationResult:
    """Giải bài toán 0/1 Knapsack bằng thuật toán kết hợp chặt SA + Local Beam kèm X-Ray telemetry."""
    cfg = config or SALocalBeamConfig()
    start_time = time.perf_counter()

    if problem.n == 0 or problem.capacity <= 0:
        return OptimizationResult(
            algorithm="SA + Local Beam",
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
    beam_width = max(2, int(cfg.beam_width))
    max_iterations = max(1, int(cfg.max_iterations))
    if cfg.max_nfe is not None and cfg.max_nfe > 0:
        max_iterations = max(max_iterations, int(cfg.max_nfe))
    stagnation_limit = max(3, int(cfg.stagnation_limit))
    sa_steps = max(1, int(cfg.sa_steps_per_beam))
    sample_budget = problem.n if problem.n <= 48 else max(32, min(64, problem.n // 6))
    distance_stride = max(1, problem.n // 64)
    report_stride = max(1, min(180, max_iterations) // 40)

    beam: list[_BeamState] = []
    seen_initial: set[bytes] = set()
    nfe = 0
    for slot in range(beam_width * 3):
        if len(beam) >= beam_width:
            break
        if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
            break
        fill = 0.35 + 0.50 * ((slot % beam_width) / max(1, beam_width))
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

    stochastic_slots = max(1, beam_width // 3)
    elite_slots = max(1, beam_width - stochastic_slots)

    mean_item_val = sum(problem.values) / max(1, problem.n)
    if cfg.adaptive_temp:
        base_t0 = estimate_adaptive_initial_temp(
            problem, target_acceptance=0.75, seed=cfg.seed
        )
    elif mean_item_val > float(cfg.initial_temp) * 2.0:
        base_t0 = max(
            float(cfg.initial_temp),
            estimate_adaptive_initial_temp(
                problem, target_acceptance=0.75, seed=cfg.seed
            ),
        )
    else:
        base_t0 = float(cfg.initial_temp)
    temperature = base_t0
    convergence_history: list[float] = []
    nfe_history: list[int] = []
    time_history_ms: list[float] = []
    diversity_history: list[float] = []
    temperature_history: list[float] = []
    reheat_iterations: list[int] = []
    stagnation_counter = 0
    iterations_completed = 0

    for iteration in range(1, max_iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
            break

        pool: dict[bytes, _BeamState] = {state.signature: state for state in beam}

        # Pha 1: Mở rộng láng giềng chùm tia kết hợp bước nhảy Metropolis vi phân O(1)
        for state in beam:
            if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
                break
            rem_nfe = None if cfg.max_nfe is None else max(0, cfg.max_nfe - nfe)
            neighbors, evals_nb = _generate_neighbors_counted(
                state, problem, rng, sample_budget, max_evals=rem_nfe
            )
            nfe += evals_nb
            for neighbor in neighbors:
                if neighbor.signature not in pool:
                    pool[neighbor.signature] = neighbor

            if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
                break
            allowed_sa = (
                sa_steps
                if cfg.max_nfe is None
                else min(sa_steps, max(0, cfg.max_nfe - nfe))
            )
            if allowed_sa > 0:
                annealed, evals_sa = _metropolis_step(
                    state, problem, temperature, allowed_sa, rng
                )
                nfe += evals_sa
                if annealed.signature not in pool:
                    pool[annealed.signature] = annealed

        ranked = sorted(
            pool.values(),
            key=lambda s: (s.value, -s.weight),
            reverse=True,
        )

        # Pha 2: Chọn lọc chùm tia theo phân bố Boltzmann có cộng thưởng đa dạng Hamming
        next_beam = ranked[:elite_slots]
        remaining = ranked[elite_slots : elite_slots + beam_width * 6]

        if stochastic_slots > 0 and remaining:
            leader_sig = next_beam[0].signature
            ref_val = next_beam[-1].value
            eff_temp = max(temperature * 0.15, 0.5)
            candidates = list(remaining)

            for _ in range(min(stochastic_slots, len(candidates))):
                weights_boltzmann: list[float] = []
                for cand in candidates:
                    div_bonus = 1.0 + 0.06 * _hamming_distance_sampled(
                        cand.signature, leader_sig, distance_stride
                    )
                    delta_v = (cand.value * div_bonus) - ref_val
                    w = math.exp(max(-50.0, min(20.0, delta_v / eff_temp)))
                    weights_boltzmann.append(w)

                total_w = sum(weights_boltzmann)
                if total_w <= 1e-15:
                    picked_idx = 0
                else:
                    r_draw = rng.random() * total_w
                    acc = 0.0
                    picked_idx = len(candidates) - 1
                    for idx_c, w_c in enumerate(weights_boltzmann):
                        acc += w_c
                        if acc >= r_draw:
                            picked_idx = idx_c
                            break
                next_beam.append(candidates.pop(picked_idx))

        beam = next_beam

        if beam[0].value > best_state.value + 1e-9:
            best_state = beam[0]
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        # Pha 3: Tái nung nhiệt Reheating và làm mới nửa dưới chùm tia khi đứng yên
        if (
            stagnation_counter >= stagnation_limit
            and beam_width > 1
            and (cfg.max_nfe is None or nfe < cfg.max_nfe)
        ):
            temperature = max(temperature, base_t0 * 0.30)
            reheat_iterations.append(iteration)
            preserve_count = max(1, beam_width // 2)
            refreshed = list(beam[:preserve_count])
            seen_sigs = {s.signature for s in refreshed}
            for idx in range(preserve_count, len(beam)):
                if cfg.max_nfe is not None and nfe >= cfg.max_nfe:
                    refreshed.append(beam[idx])
                    continue
                perturbed = _perturb_state(beam[idx], problem, rng)
                nfe += 1
                allowed_re = (
                    sa_steps * 2
                    if cfg.max_nfe is None
                    else min(sa_steps * 2, max(0, cfg.max_nfe - nfe))
                )
                if allowed_re > 0:
                    annealed_pert, evals_re = _metropolis_step(
                        perturbed, problem, temperature, allowed_re, rng
                    )
                    nfe += evals_re
                else:
                    annealed_pert = perturbed
                if annealed_pert.signature not in seen_sigs:
                    seen_sigs.add(annealed_pert.signature)
                    refreshed.append(annealed_pert)
                elif cfg.max_nfe is None or nfe < cfg.max_nfe:
                    sol, val, wt = problem.random_feasible_solution(rng)
                    nfe += 1
                    refreshed.append(_build_state(sol, val, wt))
                else:
                    refreshed.append(annealed_pert)
            beam = refreshed
            stagnation_counter = 0

        temperature_history.append(temperature)
        temperature = max(cfg.min_temp, temperature * cfg.cooling_rate)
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
        algorithm="SA + Local Beam",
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
        temperature_history=temperature_history,
        reheat_iterations=reheat_iterations,
    )
