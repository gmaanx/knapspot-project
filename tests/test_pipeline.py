from __future__ import annotations

import random
from threading import Event
import unittest

from core.knapsack import KnapsackItem, KnapsackProblem, OptimizationResult
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing


def _make_sample_items() -> list[KnapsackItem]:
    return [
        KnapsackItem("i1", "Item 1", weight=10, value=60.0),
        KnapsackItem("i2", "Item 2", weight=20, value=100.0),
        KnapsackItem("i3", "Item 3", weight=30, value=120.0),
        KnapsackItem("i4", "Item 4", weight=25, value=50.0),
    ]


class TestKnapsackCoreModel(unittest.TestCase):
    """Kiểm thử mô hình hóa bài toán 0/1 Knapsack và các toán tử sửa nghiệm cơ sở."""

    def setUp(self) -> None:
        self.problem = KnapsackProblem(items=_make_sample_items(), capacity=50)

    def test_01_evaluate(self) -> None:
        val, wt = self.problem.evaluate([1, 1, 0, 0])
        self.assertAlmostEqual(val, 160.0)
        self.assertEqual(wt, 30)

        val_empty, wt_empty = self.problem.evaluate([0, 0, 0, 0])
        self.assertAlmostEqual(val_empty, 0.0)
        self.assertEqual(wt_empty, 0)

    def test_02_is_feasible(self) -> None:
        self.assertTrue(self.problem.is_feasible([0, 1, 1, 0]))
        self.assertFalse(self.problem.is_feasible([1, 1, 1, 0]))

    def test_03_fitness_with_penalty(self) -> None:
        self.assertAlmostEqual(self.problem.fitness_with_penalty([0, 1, 1, 0]), 220.0)
        overloaded = self.problem.fitness_with_penalty([1, 1, 1, 0], penalty_factor=10.0)
        self.assertAlmostEqual(overloaded, 180.0)

    def test_04_greedy_repair(self) -> None:
        original = [1, 1, 1, 1]
        repaired, val, wt = self.problem.greedy_repair(original, refill=True)
        self.assertEqual(original, [1, 1, 1, 1], "Không được làm thay đổi mảng đầu vào")
        self.assertLessEqual(wt, self.problem.capacity)
        eval_val, eval_wt = self.problem.evaluate(repaired)
        self.assertAlmostEqual(val, eval_val)
        self.assertEqual(wt, eval_wt)
        self.assertGreaterEqual(val, 160.0)

    def test_05_random_feasible_solution(self) -> None:
        rng = random.Random(123)
        for _ in range(10):
            sol, val, wt = self.problem.random_feasible_solution(rng)
            self.assertEqual(len(sol), self.problem.n)
            self.assertTrue(all(bit in (0, 1) for bit in sol))
            self.assertLessEqual(wt, self.problem.capacity)
            eval_val, eval_wt = self.problem.evaluate(sol)
            self.assertAlmostEqual(val, eval_val)
            self.assertEqual(wt, eval_wt)


class TestSimulatedAnnealingSolver(unittest.TestCase):
    """Kiểm thử thuật toán Simulated Annealing với đánh giá gia tăng O(1)."""

    def setUp(self) -> None:
        rng = random.Random(99)
        items = [
            KnapsackItem(f"id_{i}", f"Item {i}", rng.randint(10, 45), float(rng.randint(25, 120)))
            for i in range(40)
        ]
        self.problem = KnapsackProblem(items=items, capacity=420)

    def test_01_returns_valid_optimization_result(self) -> None:
        cfg = SimulatedAnnealingConfig(
            initial_temp=800.0, cooling_rate=0.985, max_iterations=300, seed=42
        )
        res = solve_simulated_annealing(self.problem, cfg)
        self.assertIsInstance(res, OptimizationResult)
        self.assertEqual(res.algorithm, "Simulated Annealing")
        self.assertEqual(len(res.best_solution), self.problem.n)
        self.assertTrue(all(bit in (0, 1) for bit in res.best_solution))
        self.assertLessEqual(res.total_weight, self.problem.capacity)
        eval_val, eval_wt = self.problem.evaluate(res.best_solution)
        self.assertAlmostEqual(res.best_value, eval_val)
        self.assertEqual(res.total_weight, eval_wt)

    def test_02_convergence_history_and_quality(self) -> None:
        cfg = SimulatedAnnealingConfig(
            initial_temp=1000.0, cooling_rate=0.99, max_iterations=400, seed=7
        )
        res = solve_simulated_annealing(self.problem, cfg)
        self.assertEqual(len(res.convergence_history), res.iterations_completed)
        for a, b in zip(res.convergence_history, res.convergence_history[1:]):
            self.assertGreaterEqual(b + 1e-9, a)
        self.assertGreater(res.best_value, 900.0)

    def test_03_respects_cancel_event_and_callback(self) -> None:
        called: list[tuple[int, int, float]] = []
        cancel = Event()

        def _cb(step: int, total: int, best: float) -> None:
            called.append((step, total, best))
            cancel.set()

        cfg = SimulatedAnnealingConfig(max_iterations=500, seed=42)
        res = solve_simulated_annealing(
            self.problem, cfg, progress_callback=_cb, cancel_event=cancel
        )
        self.assertTrue(len(called) >= 1)
        self.assertLess(res.iterations_completed, 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
