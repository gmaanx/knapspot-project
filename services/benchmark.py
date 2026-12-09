from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import random
import statistics
from threading import Event
import time
from typing import Callable

import numpy as np

from core.exact_oracle import ExactOracleResult, solve_exact_oracle
from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem, OptimizationResult
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.sa_local_beam import SALocalBeamConfig, solve_sa_local_beam
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing
from core.vikor import compute_vikor_compromise

SuiteProgressCallback = Callable[[int, int, str], None]


class CorrelationType(str, Enum):
    UNCORRELATED = "uncorrelated"
    WEAKLY_CORRELATED = "weakly_correlated"
    STRONGLY_CORRELATED = "strongly_correlated"
    SUBSET_SUM = "subset_sum"
    INVERSE_STRONGLY_CORRELATED = "inverse_strongly_correlated"
    LARGE_WEIGHT = "large_weight"

    @property
    def label(self) -> str:
        labels = {
            CorrelationType.UNCORRELATED: "Uncorrelated",
            CorrelationType.WEAKLY_CORRELATED: "Weakly Correlated",
            CorrelationType.STRONGLY_CORRELATED: "Strongly Correlated",
            CorrelationType.SUBSET_SUM: "Subset-Sum (v = w)",
            CorrelationType.INVERSE_STRONGLY_CORRELATED: "Inverse Strongly Correlated",
            CorrelationType.LARGE_WEIGHT: "Large-Weight High Precision",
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
    avg_nfe: float = 0.0
    best_gap_pct: float = 0.0
    mean_gap_pct: float = 0.0
    wilcoxon_p_vs_winner: float | None = None
    mean_nfe_axis: list[float] = field(default_factory=list)
    mean_time_axis_ms: list[float] = field(default_factory=list)
    mean_diversity: list[float] = field(default_factory=list)
    mean_temperature: list[float] = field(default_factory=list)
    reheat_iterations: list[int] = field(default_factory=list)
    vikor_q: float = 0.0
    is_vikor_compromise: bool = False


@dataclass
class BenchmarkSuiteResult:
    dataset_name: str
    item_count: int
    capacity: int
    num_runs: int
    summaries: list[AlgorithmRunSummary]
    winner_name: str
    total_elapsed_ms: float
    oracle: ExactOracleResult | None = None
    iso_nfe_budget: int | None = None


def wilcoxon_signed_rank_pvalue(
    samples_a: list[float],
    samples_b: list[float],
) -> float | None:
    """Kiểm định phi tham số hai phía Wilcoxon Signed-Rank Test cho các lượt chạy ghép cặp theo Seed."""
    n_pairs = min(len(samples_a), len(samples_b))
    if n_pairs < 5:
        return None

    diffs = [float(samples_a[i]) - float(samples_b[i]) for i in range(n_pairs)]
    non_zero = [(abs(d), 1 if d > 0.0 else -1) for d in diffs if abs(d) > 1e-9]
    m = len(non_zero)
    if m == 0:
        return 1.0

    # Xếp hạng độ lớn |d_i| có xử lý đồng hạng bằng trung bình cộng (average tie-ranking)
    indexed = sorted(enumerate(non_zero), key=lambda pair: pair[1][0])
    ranks = [0.0] * m
    tie_group_sizes: list[int] = []
    pos = 0
    while pos < m:
        end = pos + 1
        base_mag = indexed[pos][1][0]
        while end < m and abs(indexed[end][1][0] - base_mag) <= 1e-9:
            end += 1
        avg_rank = 0.5 * ((pos + 1) + end)
        for k in range(pos, end):
            ranks[indexed[k][0]] = avg_rank
        if end - pos > 1:
            tie_group_sizes.append(end - pos)
        pos = end

    w_plus = sum(r for r, (_, sign) in zip(ranks, non_zero) if sign > 0)
    w_minus = sum(r for r, (_, sign) in zip(ranks, non_zero) if sign < 0)
    w_obs = min(w_plus, w_minus)

    # Phân phối chính xác rời rạc bằng quy hoạch động trên 2*r_j (luôn là số nguyên!) khi m <= 50
    if m <= 50:
        doubled_ranks = [int(round(2.0 * r)) for r in ranks]
        total_sum = sum(doubled_ranks)
        dp = np.zeros(total_sum + 1, dtype=np.float64)
        dp[0] = 1.0
        for u in doubled_ranks:
            dp[u:] += dp[:-u]
        threshold = int(round(2.0 * w_obs))
        s_grid = np.arange(total_sum + 1, dtype=np.int64)
        tail_mask = np.minimum(s_grid, total_sum - s_grid) <= threshold
        p_exact = float(np.sum(dp[tail_mask]) / (2.0**m))
        return min(1.0, max(0.0, p_exact))

    # Xấp xỉ chuẩn có hiệu chỉnh đồng hạng và hiệu chỉnh liên tục khi m > 50
    mean_w = m * (m + 1) / 4.0
    tie_corr = sum(t * (t * t - 1) for t in tie_group_sizes)
    var_w = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = (abs(w_obs - mean_w) - 0.5) / math.sqrt(var_w)
    if z <= 0.0:
        return 1.0
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))


def generate_synthetic_dataset(
    n_items: int,
    correlation: CorrelationType | str = CorrelationType.UNCORRELATED,
    capacity_ratio: float = 0.50,
    seed: int = 42,
) -> KnapsackProblem:
    """Sinh các lớp dữ liệu chuẩn hóa theo Pisinger (2005) - Where are the hard knapsack problems?"""
    corr_enum = (
        correlation
        if isinstance(correlation, CorrelationType)
        else CorrelationType(str(correlation))
    )
    rng = random.Random(seed)
    items: list[KnapsackItem] = []

    for idx in range(1, n_items + 1):
        if corr_enum == CorrelationType.UNCORRELATED:
            weight = rng.randint(10, 100)
            value = float(rng.randint(10, 100))
        elif corr_enum == CorrelationType.WEAKLY_CORRELATED:
            weight = rng.randint(10, 100)
            value = float(max(1, weight + rng.randint(-15, 15)))
        elif corr_enum == CorrelationType.STRONGLY_CORRELATED:
            weight = rng.randint(10, 100)
            value = float(weight + 25)
        elif corr_enum == CorrelationType.SUBSET_SUM:
            # Pisinger Subset-Sum: mọi mật độ v_i / w_i = 1.0 -> vô hiệu hóa hoàn toàn sắp xếp tham lam
            weight = rng.randint(10, 100)
            value = float(weight)
        elif corr_enum == CorrelationType.INVERSE_STRONGLY_CORRELATED:
            # Pisinger Inverse Strongly Correlated: w_i = v_i + 25 -> bẫy tỷ số v_i/w_i thiên vị vật nặng
            v_int = rng.randint(10, 100)
            weight = v_int + 25
            value = float(v_int)
        else:
            # Large-Weight High Precision: W ~ 10^8 vượt ngưỡng bộ nhớ giả đa thức O(N*W) của 1D-DP
            weight = rng.randint(100_000, 2_000_000)
            value = float(weight + 250_000)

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


def _average_histories(histories: list[list[float] | list[int]]) -> list[float]:
    valid = [h for h in histories if h]
    if not valid:
        return []
    max_len = max(len(h) for h in valid)
    if max_len == 0:
        return []
    averaged: list[float] = []
    for step in range(max_len):
        step_vals = [
            float(h[step]) if step < len(h) else float(h[-1])
            for h in valid
        ]
        averaged.append(sum(step_vals) / len(step_vals))
    return averaged


def _summarize_runs(
    algorithm: str,
    runs: list[OptimizationResult],
    oracle: ExactOracleResult | None = None,
) -> AlgorithmRunSummary:
    values = [r.best_value for r in runs]
    utilizations = [r.utilization_pct for r in runs]
    runtimes = [r.runtime_ms for r in runs]
    nfes = [float(r.nfe) for r in runs]
    best_result = max(runs, key=lambda r: (r.best_value, -r.runtime_ms))

    best_val = max(values)
    mean_val = statistics.fmean(values)
    best_gap = oracle.optimality_gap_pct(best_val) if oracle is not None else 0.0
    mean_gap = oracle.optimality_gap_pct(mean_val) if oracle is not None else 0.0

    return AlgorithmRunSummary(
        algorithm=algorithm,
        runs=runs,
        best_value=best_val,
        mean_value=mean_val,
        worst_value=min(values),
        std_dev=statistics.stdev(values) if len(values) > 1 else 0.0,
        mean_utilization_pct=statistics.fmean(utilizations),
        best_utilization_pct=best_result.utilization_pct,
        avg_runtime_ms=statistics.fmean(runtimes),
        mean_convergence=_average_histories([r.convergence_history for r in runs]),
        best_result=best_result,
        avg_nfe=statistics.fmean(nfes) if nfes else 0.0,
        best_gap_pct=best_gap,
        mean_gap_pct=mean_gap,
        mean_nfe_axis=_average_histories([r.nfe_history for r in runs]),
        mean_time_axis_ms=_average_histories([r.time_history_ms for r in runs]),
        mean_diversity=_average_histories([r.diversity_history for r in runs]),
        mean_temperature=_average_histories([r.temperature_history for r in runs]),
        reheat_iterations=list(best_result.reheat_iterations),
    )


def run_benchmark_suite(
    problem: KnapsackProblem,
    sa_config: SimulatedAnnealingConfig,
    beam_config: LocalBeamConfig,
    firefly_config: FireflyConfig,
    hybrid_config: SALocalBeamConfig | None = None,
    include_ablation: bool = True,
    num_runs: int = 1,
    base_seed: int = 42,
    iso_nfe_budget: int | None = None,
    progress_callback: SuiteProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> BenchmarkSuiteResult:
    suite_start = time.perf_counter()
    runs_count = max(1, int(num_runs))
    hyb_cfg_base = hybrid_config or SALocalBeamConfig()
    nfe_cap = int(iso_nfe_budget) if (iso_nfe_budget is not None and iso_nfe_budget > 0) else None

    oracle = solve_exact_oracle(problem)

    hybrid_runs: list[OptimizationResult] = []
    firefly_runs: list[OptimizationResult] = []
    sa_runs: list[OptimizationResult] = []
    beam_runs: list[OptimizationResult] = []

    solvers: list[tuple[str, list[OptimizationResult]]] = [
        ("SA + Local Beam", hybrid_runs),
        ("Binary Firefly Algorithm", firefly_runs),
    ]
    if include_ablation:
        solvers.extend(
            [
                ("Simulated Annealing", sa_runs),
                ("Local Beam Search", beam_runs),
            ]
        )

    total_units = runs_count * len(solvers)
    completed_units = 0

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

            if algo_name == "SA + Local Beam":
                cfg_h = SALocalBeamConfig(
                    beam_width=hyb_cfg_base.beam_width,
                    max_iterations=hyb_cfg_base.max_iterations,
                    initial_temp=hyb_cfg_base.initial_temp,
                    cooling_rate=hyb_cfg_base.cooling_rate,
                    min_temp=hyb_cfg_base.min_temp,
                    sa_steps_per_beam=hyb_cfg_base.sa_steps_per_beam,
                    stagnation_limit=hyb_cfg_base.stagnation_limit,
                    seed=run_seed,
                    max_nfe=nfe_cap or hyb_cfg_base.max_nfe,
                    adaptive_temp=hyb_cfg_base.adaptive_temp,
                )
                result = solve_sa_local_beam(
                    problem, cfg_h, cancel_event=cancel_event
                )
            elif algo_name == "Simulated Annealing":
                eff_sa_nfe = nfe_cap or sa_config.max_nfe
                eff_cool = sa_config.cooling_rate
                if eff_sa_nfe is not None and eff_sa_nfe > sa_config.max_iterations:
                    eff_cool = sa_config.cooling_rate ** (
                        sa_config.max_iterations / float(eff_sa_nfe)
                    )
                cfg = SimulatedAnnealingConfig(
                    initial_temp=sa_config.initial_temp,
                    cooling_rate=eff_cool,
                    min_temp=sa_config.min_temp,
                    max_iterations=sa_config.max_iterations,
                    seed=run_seed,
                    max_nfe=eff_sa_nfe,
                    adaptive_temp=sa_config.adaptive_temp,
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
                    max_nfe=nfe_cap or beam_config.max_nfe,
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
                    max_nfe=nfe_cap or firefly_config.max_nfe,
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
            summaries.append(_summarize_runs(algo_name, bucket, oracle=oracle))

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
        winner_vals = [r.best_value for r in winner.runs]
        for s in summaries:
            if s.algorithm == winner_name:
                s.wilcoxon_p_vs_winner = None
            else:
                comp_vals = [r.best_value for r in s.runs]
                s.wilcoxon_p_vs_winner = wilcoxon_signed_rank_pvalue(
                    winner_vals, comp_vals
                )

        # Xếp hạng thỏa hiệp đa tiêu chí VIKOR giữa Chất lượng trung bình (max), Độ lệch chuẩn (min) và Thời gian (min)
        vikor_res = compute_vikor_compromise(
            decision_matrix=[
                [s.mean_value, s.std_dev, s.avg_runtime_ms] for s in summaries
            ],
            weights=[0.55, 0.25, 0.20],
            maximize_flags=[True, False, False],
            v_consensus=0.5,
        )
        for idx, s in enumerate(summaries):
            s.vikor_q = vikor_res.q_values[idx]
            s.is_vikor_compromise = idx == vikor_res.compromise_index

    total_elapsed_ms = (time.perf_counter() - suite_start) * 1000.0
    return BenchmarkSuiteResult(
        dataset_name=problem.name,
        item_count=problem.n,
        capacity=problem.capacity,
        num_runs=min(len(s.runs) for s in summaries) if summaries else 0,
        summaries=summaries,
        winner_name=winner_name,
        total_elapsed_ms=total_elapsed_ms,
        oracle=oracle,
        iso_nfe_budget=nfe_cap,
    )
