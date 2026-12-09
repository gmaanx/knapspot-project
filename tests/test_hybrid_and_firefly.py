from __future__ import annotations

import random
import unittest

from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.sa_local_beam import SALocalBeamConfig, solve_sa_local_beam
from core.simulated_annealing import SimulatedAnnealingConfig
from services.benchmark import run_benchmark_suite


class TestBeamHybridAndFirefly(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(42)
        items = [
            KnapsackItem(
                f"item_{i}",
                f"Item {i}",
                weight=rng.randint(10, 60),
                value=float(rng.randint(20, 140)),
            )
            for i in range(60)
        ]
        self.problem = KnapsackProblem(items=items, capacity=850)

    def test_local_beam_feasible_and_monotonic(self) -> None:
        res = solve_local_beam(
            self.problem,
            LocalBeamConfig(beam_width=6, max_iterations=80, seed=42),
        )
        self.assertTrue(res.is_feasible)
        self.assertEqual(res.total_weight, self.problem.evaluate(res.best_solution)[1])
        self.assertAlmostEqual(
            res.best_value, self.problem.evaluate(res.best_solution)[0]
        )

    def test_sa_local_beam_hybrid_feasible_and_strong(self) -> None:
        res = solve_sa_local_beam(
            self.problem,
            SALocalBeamConfig(
                beam_width=8,
                max_iterations=100,
                initial_temp=600.0,
                cooling_rate=0.98,
                seed=42,
            ),
        )
        self.assertEqual(res.algorithm, "SA + Local Beam")
        self.assertTrue(res.is_feasible)
        self.assertLessEqual(res.total_weight, self.problem.capacity)
        eval_val, eval_wt = self.problem.evaluate(res.best_solution)
        self.assertAlmostEqual(res.best_value, eval_val)
        self.assertEqual(res.total_weight, eval_wt)
        for a, b in zip(res.convergence_history, res.convergence_history[1:]):
            self.assertGreaterEqual(b + 1e-9, a)

    def test_binary_firefly_feasible(self) -> None:
        res = solve_binary_firefly(
            self.problem,
            FireflyConfig(population_size=14, max_iterations=60, seed=42),
        )
        self.assertTrue(res.is_feasible)
        eval_val, eval_wt = self.problem.evaluate(res.best_solution)
        self.assertAlmostEqual(res.best_value, eval_val)
        self.assertEqual(res.total_weight, eval_wt)

    def test_benchmark_suite_ablation_and_core_modes(self) -> None:
        suite_full = run_benchmark_suite(
            problem=self.problem,
            sa_config=SimulatedAnnealingConfig(max_iterations=120),
            beam_config=LocalBeamConfig(beam_width=4, max_iterations=40),
            firefly_config=FireflyConfig(population_size=10, max_iterations=30),
            hybrid_config=SALocalBeamConfig(beam_width=4, max_iterations=40),
            include_ablation=True,
            num_runs=2,
            base_seed=42,
        )
        self.assertEqual(
            [s.algorithm for s in suite_full.summaries],
            [
                "SA + Local Beam",
                "Binary Firefly Algorithm",
                "Simulated Annealing",
                "Local Beam Search",
            ],
        )

        suite_core = run_benchmark_suite(
            problem=self.problem,
            sa_config=SimulatedAnnealingConfig(max_iterations=120),
            beam_config=LocalBeamConfig(beam_width=4, max_iterations=40),
            firefly_config=FireflyConfig(population_size=10, max_iterations=30),
            hybrid_config=SALocalBeamConfig(beam_width=4, max_iterations=40),
            include_ablation=False,
            num_runs=2,
            base_seed=42,
        )
        self.assertEqual(
            [s.algorithm for s in suite_core.summaries],
            ["SA + Local Beam", "Binary Firefly Algorithm"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
