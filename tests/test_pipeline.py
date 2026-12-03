from __future__ import annotations

import random
from threading import Event
import unittest

from core.knapsack import KnapsackItem, KnapsackProblem, OptimizationResult
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing


def _make_sample_items() -> list[KnapsackItem]:
    return [
        KnapsackItem("i1", "Item 1", weight=10, value=60.0),   # ratio 6.0
        KnapsackItem("i2", "Item 2", weight=20, value=100.0),  # ratio 5.0
        KnapsackItem("i3", "Item 3", weight=30, value=120.0),  # ratio 4.0
        KnapsackItem("i4", "Item 4", weight=25, value=50.0),   # ratio 2.0
    ]


class _IndependentKnapsackForTV2(KnapsackProblem):
    """Dùng tự động khi TV1 chưa gộp code để TV2 (Thiên Đức) vẫn tự chấm bài độc lập 100%."""

    def evaluate(self, solution: list[int]) -> tuple[float, int]:
        val = sum(self.values[i] for i, b in enumerate(solution) if b)
        wt = sum(self.weights[i] for i, b in enumerate(solution) if b)
        return val, wt

    def is_feasible(self, solution: list[int]) -> bool:
        return self.evaluate(solution)[1] <= self.capacity

    def fitness_with_penalty(
        self, solution: list[int], penalty_factor: float | None = None
    ) -> float:
        val, wt = self.evaluate(solution)
        if wt <= self.capacity:
            return val
        factor = self.penalty_factor if penalty_factor is None else penalty_factor
        return val - factor * (wt - self.capacity)

    def greedy_repair(
        self,
        solution: list[int],
        refill: bool = False,
        rng: random.Random | None = None,
        refill_jitter: float = 0.0,
    ) -> tuple[list[int], float, int]:
        rep = list(solution)
        val, wt = self.evaluate(rep)
        if wt > self.capacity:
            for idx in self.indices_by_ratio_asc:
                if rep[idx]:
                    rep[idx] = 0
                    wt -= self.weights[idx]
                    val -= self.values[idx]
                    if wt <= self.capacity:
                        break
        if refill and wt < self.capacity:
            for idx in self.indices_by_ratio_desc:
                if not rep[idx] and wt + self.weights[idx] <= self.capacity:
                    if rng is None or refill_jitter <= 0.0 or rng.random() >= refill_jitter:
                        rep[idx] = 1
                        wt += self.weights[idx]
                        val += self.values[idx]
        return rep, val, wt

    def random_feasible_solution(
        self, rng: random.Random, fill_ratio: float | None = None
    ) -> tuple[list[int], float, int]:
        sol = [0] * self.n
        if self.n == 0 or self.capacity <= 0:
            return sol, 0.0, 0
        ratio = rng.uniform(0.45, 0.85) if fill_ratio is None else fill_ratio
        target = max(1, int(self.capacity * max(0.1, min(1.0, ratio))))
        indices = list(range(self.n))
        rng.shuffle(indices)
        val, wt = 0.0, 0
        for idx in indices:
            if wt + self.weights[idx] <= target:
                sol[idx] = 1
                wt += self.weights[idx]
                val += self.values[idx]
        return sol, val, wt


def _build_problem_for_tv2(items: list[KnapsackItem], capacity: int) -> KnapsackProblem:
    prob = KnapsackProblem(items=items, capacity=capacity)
    try:
        prob.evaluate([0] * len(items))
        return prob
    except NotImplementedError:
        return _IndependentKnapsackForTV2(items=items, capacity=capacity)


class TestTV1HuynhTriet(unittest.TestCase):
    """Bộ test tự chấm cho TV1 (Huỳnh Triết) - File: core/knapsack.py."""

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
        self.assertTrue(self.problem.is_feasible([0, 1, 1, 0]))   # weight = 50 <= 50
        self.assertFalse(self.problem.is_feasible([1, 1, 1, 0]))  # weight = 60 > 50

    def test_03_fitness_with_penalty(self) -> None:
        self.assertAlmostEqual(self.problem.fitness_with_penalty([0, 1, 1, 0]), 220.0)
        overloaded = self.problem.fitness_with_penalty([1, 1, 1, 0], penalty_factor=10.0)
        # total_value = 280, overflow = 60 - 50 = 10 -> 280 - 10 * 10 = 180
        self.assertAlmostEqual(overloaded, 180.0)

    def test_04_greedy_repair(self) -> None:
        original = [1, 1, 1, 1]  # weight = 85 > 50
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


class TestTV2ThienDuc(unittest.TestCase):
    """Bộ test tự chấm cho TV2 (Thiên Đức) - File: core/simulated_annealing.py."""

    def setUp(self) -> None:
        rng = random.Random(99)
        items = [
            KnapsackItem(f"id_{i}", f"Item {i}", rng.randint(10, 45), float(rng.randint(25, 120)))
            for i in range(40)
        ]
        self.problem = _build_problem_for_tv2(items, capacity=420)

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
        # Lịch sử hội tụ của kỷ lục best_value phải không giảm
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
