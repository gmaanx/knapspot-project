from __future__ import annotations

import itertools
from pathlib import Path
import random
import unittest

from core.exact_oracle import compute_dantzig_bounds, solve_exact_oracle
from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.sa_local_beam import SALocalBeamConfig, solve_sa_local_beam
from core.simulated_annealing import (
    SimulatedAnnealingConfig,
    estimate_adaptive_initial_temp,
    solve_simulated_annealing,
)
from core.vikor import compute_vikor_compromise
from services.benchmark import (
    CorrelationType,
    generate_synthetic_dataset,
    run_benchmark_suite,
    wilcoxon_signed_rank_pvalue,
)
from services.csv_service import build_spotify_knapsack, load_tracks_from_csv
from services.spotify_optimizer import solve_pareto_knapsack


def _brute_force_optimum(problem: KnapsackProblem) -> float:
    best = 0.0
    for bits in itertools.product((0, 1), repeat=problem.n):
        sol = list(bits)
        if problem.is_feasible(sol):
            val, _ = problem.evaluate(sol)
            if val > best:
                best = val
    return best


class TestExactOracleAndExperimentalRigor(unittest.TestCase):
    def test_exact_dp_matches_bruteforce_and_dantzig_upper_bound(self) -> None:
        for seed in (7, 19, 101):
            rng = random.Random(seed)
            items = [
                KnapsackItem(
                    f"it_{i}",
                    f"Item {i}",
                    weight=rng.randint(5, 35),
                    value=float(rng.randint(10, 95)),
                )
                for i in range(13)
            ]
            prob = KnapsackProblem(items=items, capacity=110)
            brute_opt = _brute_force_optimum(prob)
            oracle = solve_exact_oracle(prob)
            self.assertTrue(oracle.is_exact)
            self.assertAlmostEqual(oracle.reference_value, brute_opt, places=5)
            self.assertLessEqual(oracle.greedy_baseline_value, brute_opt + 1e-9)
            self.assertGreaterEqual(oracle.dantzig_upper_bound + 1e-9, brute_opt)

    def test_nonlinear_submodular_breaks_dp_and_respects_concave_dantzig_bound(self) -> None:
        rng = random.Random(55)
        items = [
            KnapsackItem(
                f"tr_{i}",
                f"Track {i}",
                weight=rng.randint(8, 28),
                value=float(rng.randint(30, 100)),
            )
            for i in range(12)
        ]
        group_ids = [i % 4 for i in range(12)]
        prob = KnapsackProblem(
            items=items,
            capacity=75,
            group_ids=group_ids,
            group_decay=0.72,
            max_per_group=2,
        )
        self.assertFalse(prob.is_linear_separable)
        brute_opt = _brute_force_optimum(prob)
        oracle = solve_exact_oracle(prob)
        self.assertFalse(oracle.is_exact)
        self.assertGreaterEqual(oracle.reference_value + 1e-6, brute_opt)

        for solver in (
            lambda: solve_sa_local_beam(
                prob, SALocalBeamConfig(beam_width=6, max_iterations=40, seed=42)
            ),
            lambda: solve_binary_firefly(
                prob, FireflyConfig(population_size=12, max_iterations=35, seed=42)
            ),
            lambda: solve_simulated_annealing(
                prob, SimulatedAnnealingConfig(max_iterations=250, seed=42)
            ),
            lambda: solve_local_beam(
                prob, LocalBeamConfig(beam_width=6, max_iterations=40, seed=42)
            ),
        ):
            res = solver()
            self.assertTrue(prob.is_feasible(res.best_solution))
            val, wt = prob.evaluate(res.best_solution)
            self.assertAlmostEqual(res.best_value, val, places=5)
            self.assertEqual(res.total_weight, wt)
            self.assertLessEqual(res.best_value, brute_opt + 1e-6)

    def test_pisinger_six_classes_and_large_weight_oracle_handoff(self) -> None:
        for corr in CorrelationType:
            prob = generate_synthetic_dataset(n_items=60, correlation=corr, seed=42)
            self.assertEqual(prob.n, 60)
            oracle = solve_exact_oracle(prob)
            if corr == CorrelationType.LARGE_WEIGHT:
                self.assertFalse(oracle.is_exact)
                self.assertGreater(prob.capacity, 250_000)
                self.assertGreater(oracle.reference_value, oracle.greedy_baseline_value - 1e-6)
            else:
                self.assertTrue(oracle.is_exact)
                self.assertGreaterEqual(
                    oracle.dantzig_upper_bound + 1e-6, oracle.reference_value
                )

    def test_strict_iso_nfe_budget_across_all_four_solvers(self) -> None:
        prob = generate_synthetic_dataset(
            n_items=80,
            correlation=CorrelationType.STRONGLY_CORRELATED,
            seed=42,
        )
        budget = 1500
        suite = run_benchmark_suite(
            problem=prob,
            sa_config=SimulatedAnnealingConfig(),
            beam_config=LocalBeamConfig(),
            firefly_config=FireflyConfig(),
            hybrid_config=SALocalBeamConfig(),
            include_ablation=True,
            num_runs=2,
            base_seed=42,
            iso_nfe_budget=budget,
        )
        self.assertEqual(suite.iso_nfe_budget, budget)
        self.assertIsNotNone(suite.oracle)
        for summary in suite.summaries:
            for run_res in summary.runs:
                self.assertEqual(
                    run_res.nfe,
                    budget,
                    f"{summary.algorithm} NFE={run_res.nfe} khác ngân sách khóa {budget}",
                )

    def test_wilcoxon_signed_rank_exact_distribution(self) -> None:
        self.assertIsNone(wilcoxon_signed_rank_pvalue([10.0, 12.0], [9.0, 10.0]))
        self.assertAlmostEqual(
            wilcoxon_signed_rank_pvalue([5, 5, 5, 5, 5], [5, 5, 5, 5, 5]) or 0.0,
            1.0,
        )
        p6 = wilcoxon_signed_rank_pvalue(
            [11, 13, 16, 20, 25, 31],
            [10, 11, 13, 16, 20, 25],
        )
        self.assertIsNotNone(p6)
        self.assertAlmostEqual(p6 or 0.0, 2.0 / 64.0, places=6)

        p10 = wilcoxon_signed_rank_pvalue(
            [float(100 + i * 2) for i in range(1, 11)],
            [float(100 + i) for i in range(1, 11)],
        )
        self.assertIsNotNone(p10)
        self.assertAlmostEqual(p10 or 0.0, 2.0 / 1024.0, places=7)

    def test_spotify_nonlinear_artist_diversity_integration(self) -> None:
        csv_path = Path(__file__).resolve().parent.parent / "data" / "sample_500_tracks.csv"
        tracks = load_tracks_from_csv(csv_path)[:120]
        prob_cap2, _, _ = build_spotify_knapsack(
            tracks=tracks,
            target_minutes=45,
            popularity_weight=65.0,
            recency_weight=35.0,
            artist_diversity_decay=0.85,
            max_tracks_per_artist=2,
        )
        self.assertFalse(prob_cap2.is_linear_separable)
        res = solve_sa_local_beam(
            prob_cap2, SALocalBeamConfig(beam_width=6, max_iterations=45, seed=42)
        )
        self.assertTrue(prob_cap2.is_feasible(res.best_solution))
        counts: dict[str, int] = {}
        for idx, bit in enumerate(res.best_solution):
            if bit:
                art = tracks[idx].artists.split(",")[0].strip().lower()
                counts[art] = counts.get(art, 0) + 1
        self.assertTrue(all(c <= 2 for c in counts.values()))

    def test_vikor_compromise_ranking_and_pareto_selection(self) -> None:
        # Phương án 1 cân bằng nhất giữa 2 tiêu chí đối nghịch (90, 90) so với hai cực đoan (100, 10) và (10, 100)
        res = compute_vikor_compromise(
            decision_matrix=[
                [100.0, 10.0],
                [90.0, 90.0],
                [10.0, 100.0],
            ],
            weights=[0.5, 0.5],
            maximize_flags=[True, True],
            v_consensus=0.5,
        )
        self.assertEqual(res.compromise_index, 1)
        self.assertAlmostEqual(res.q_values[1], 0.0, places=6)
        self.assertTrue(res.acceptable_advantage)
        self.assertTrue(res.acceptable_stability)

        csv_path = Path(__file__).resolve().parent.parent / "data" / "sample_500_tracks.csv"
        tracks = load_tracks_from_csv(csv_path)[:90]
        pareto = solve_pareto_knapsack(
            tracks=tracks,
            target_minutes=30,
            popularity_weight=65.0,
            recency_weight=35.0,
            target_year=2025,
        )
        self.assertEqual(len(pareto.points), 5)
        self.assertTrue(0 <= pareto.vikor_compromise_index < 5)
        self.assertTrue(pareto.points[pareto.vikor_compromise_index].is_vikor_compromise)

    def test_adaptive_temperature_scale_invariance_and_large_weight(self) -> None:
        prob_small = generate_synthetic_dataset(
            n_items=60,
            correlation=CorrelationType.STRONGLY_CORRELATED,
            seed=42,
        )
        scaled_items = [
            KnapsackItem(it.id, it.name, it.weight, it.value * 10000.0)
            for it in prob_small.items
        ]
        prob_scaled = KnapsackProblem(items=scaled_items, capacity=prob_small.capacity)
        t0_small = estimate_adaptive_initial_temp(prob_small, seed=42)
        t0_scaled = estimate_adaptive_initial_temp(prob_scaled, seed=42)
        self.assertAlmostEqual(t0_scaled / t0_small, 10000.0, delta=5.0)

        prob_lw = generate_synthetic_dataset(
            n_items=80,
            correlation=CorrelationType.LARGE_WEIGHT,
            seed=42,
        )
        res_lw = solve_sa_local_beam(
            prob_lw,
            SALocalBeamConfig(beam_width=6, max_iterations=60, seed=42, adaptive_temp=True),
        )
        oracle_lw = solve_exact_oracle(prob_lw)
        self.assertTrue(res_lw.is_feasible)
        self.assertLess(oracle_lw.optimality_gap_pct(res_lw.best_value), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
