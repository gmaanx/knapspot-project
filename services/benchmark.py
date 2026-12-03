from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
import statistics
from threading import Event
import time
from typing import Callable

from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem, OptimizationResult
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing

SuiteProgressCallback = Callable[[int, int, str], None]


class CorrelationType(str, Enum):
    UNCORRELATED = "uncorrelated"
    WEAKLY_CORRELATED = "weakly_correlated"
    STRONGLY_CORRELATED = "strongly_correlated"

    @property
    def label(self) -> str:
        labels = {
            CorrelationType.UNCORRELATED: "Uncorrelated",
            CorrelationType.WEAKLY_CORRELATED: "Weakly Correlated",
            CorrelationType.STRONGLY_CORRELATED: "Strongly Correlated",
        }
        return labels[self]


@dataclass
class AlgorithmRunSummary:
    algorithm: str
    runs: list[OptimizationResult]
    best_value: float
    mean_value: float
    worst_value: float
    std_dev: float
    mean_utilization_pct: float
    best_utilization_pct: float
    avg_runtime_ms: float
    mean_convergence: list[float]
    best_result: OptimizationResult
    is_winner: bool = False


@dataclass
class BenchmarkSuiteResult:
    dataset_name: str
    item_count: int
    capacity: int
    num_runs: int
    summaries: list[AlgorithmRunSummary]
    winner_name: str
    total_elapsed_ms: float


def generate_synthetic_dataset(
    n_items: int,
    correlation: CorrelationType | str = CorrelationType.UNCORRELATED,
    capacity_ratio: float = 0.50,
    seed: int = 42,
) -> KnapsackProblem:
    corr_enum = (
        correlation
        if isinstance(correlation, CorrelationType)
        else CorrelationType(str(correlation))
    )
    rng = random.Random(seed)
    items: list[KnapsackItem] = []

    for idx in range(1, n_items + 1):
        weight = rng.randint(10, 100)
        if corr_enum == CorrelationType.UNCORRELATED:
            value = float(rng.randint(10, 100))
        elif corr_enum == CorrelationType.WEAKLY_CORRELATED:
            value = float(max(1, weight + rng.randint(-15, 15)))
        else:
            value = float(weight + 25)

        items.append(
            KnapsackItem(
                id=f"item_{idx:04d}",
                name=f"Item #{idx:04d}",
                weight=weight,
                value=value,
            )
        )

    total_weight = sum(item.weight for item in items)
    capacity = max(10, int(total_weight * max(0.05, min(0.95, capacity_ratio))))
    name = f"Synthetic N={n_items} ({corr_enum.label})"
    return KnapsackProblem(items=items, capacity=capacity, name=name)


def _average_histories(histories: list[list[float]]) -> list[float]:
    if not histories:
        return []
    max_len = max(len(h) for h in histories)
    if max_len == 0:
        return []
    averaged: list[float] = []
    for step in range(max_len):
        step_vals = [
            h[step] if step < len(h) else h[-1]
            for h in histories
            if h
        ]
        averaged.append(sum(step_vals) / len(step_vals))
    return averaged


def _summarize_runs(
    algorithm: str,
    runs: list[OptimizationResult],
) -> AlgorithmRunSummary:
    values = [r.best_value for r in runs]
    utilizations = [r.utilization_pct for r in runs]
    runtimes = [r.runtime_ms for r in runs]
    best_result = max(runs, key=lambda r: (r.best_value, -r.runtime_ms))

    return AlgorithmRunSummary(
        algorithm=algorithm,
        runs=runs,
        best_value=max(values),
        mean_value=statistics.fmean(values),
        worst_value=min(values),
        std_dev=statistics.stdev(values) if len(values) > 1 else 0.0,
        mean_utilization_pct=statistics.fmean(utilizations),
        best_utilization_pct=best_result.utilization_pct,
        avg_runtime_ms=statistics.fmean(runtimes),
        mean_convergence=_average_histories([r.convergence_history for r in runs]),
        best_result=best_result,
    )


def run_benchmark_suite(
    problem: KnapsackProblem,
    sa_config: SimulatedAnnealingConfig,
    beam_config: LocalBeamConfig,
    firefly_config: FireflyConfig,
    num_runs: int = 1,
    base_seed: int = 42,
    progress_callback: SuiteProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> BenchmarkSuiteResult:
    suite_start = time.perf_counter()
    runs_count = max(1, int(num_runs))
    total_units = runs_count * 3
    completed_units = 0

    sa_runs: list[OptimizationResult] = []
    beam_runs: list[OptimizationResult] = []
    firefly_runs: list[OptimizationResult] = []

    solvers = [
        ("Simulated Annealing", sa_runs),
        ("Local Beam Search", beam_runs),
        ("Binary Firefly Algorithm", firefly_runs),
    ]

    for run_idx in range(runs_count):
        run_seed = base_seed + run_idx * 1009

        for algo_name, bucket in solvers:
            if cancel_event is not None and cancel_event.is_set():
                break

            if progress_callback is not None:
                progress_callback(
                    completed_units,
                    total_units,
                    f"Running {algo_name} · Run {run_idx + 1}/{runs_count}",
                )

            if algo_name == "Simulated Annealing":
                cfg = SimulatedAnnealingConfig(
                    initial_temp=sa_config.initial_temp,
                    cooling_rate=sa_config.cooling_rate,
                    min_temp=sa_config.min_temp,
                    max_iterations=sa_config.max_iterations,
                    seed=run_seed,
                )
                result = solve_simulated_annealing(
                    problem, cfg, cancel_event=cancel_event
                )
            elif algo_name == "Local Beam Search":
                cfg = LocalBeamConfig(
                    beam_width=beam_config.beam_width,
                    max_iterations=beam_config.max_iterations,
                    stagnation_limit=beam_config.stagnation_limit,
                    seed=run_seed,
                )
                result = solve_local_beam(
                    problem, cfg, cancel_event=cancel_event
                )
            else:
                cfg = FireflyConfig(
                    population_size=firefly_config.population_size,
                    max_iterations=firefly_config.max_iterations,
                    beta0=firefly_config.beta0,
                    gamma=firefly_config.gamma,
                    alpha=firefly_config.alpha,
                    seed=run_seed,
                )
                result = solve_binary_firefly(
                    problem, cfg, cancel_event=cancel_event
                )

            bucket.append(result)
            completed_units += 1

            if progress_callback is not None:
                progress_callback(
                    completed_units,
                    total_units,
                    f"Completed {algo_name} · Run {run_idx + 1}/{runs_count}",
                )

        if cancel_event is not None and cancel_event.is_set():
            break

    summaries: list[AlgorithmRunSummary] = []
    for algo_name, bucket in solvers:
        if bucket:
            summaries.append(_summarize_runs(algo_name, bucket))

    winner_name = ""
    if summaries:
        winner = max(
            summaries,
            key=lambda s: (
                round(s.mean_value, 6),
                round(s.best_value, 6),
                -s.avg_runtime_ms,
            ),
        )
        winner.is_winner = True
        winner_name = winner.algorithm

    total_elapsed_ms = (time.perf_counter() - suite_start) * 1000.0
    return BenchmarkSuiteResult(
        dataset_name=problem.name,
        item_count=problem.n,
        capacity=problem.capacity,
        num_runs=min(len(s.runs) for s in summaries) if summaries else 0,
        summaries=summaries,
        winner_name=winner_name,
        total_elapsed_ms=total_elapsed_ms,
    )
