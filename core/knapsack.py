from __future__ import annotations

from dataclasses import dataclass, field
from itertools import compress
import math
import random
from typing import Any


@dataclass(frozen=True)
class KnapsackItem:
    """Một vật phẩm (hoặc một bài hát) trong bài toán cái túi 0/1."""

    id: str
    name: str
    weight: int
    value: float

    @property
    def value_to_weight_ratio(self) -> float:
        return self.value / self.weight if self.weight > 0 else 0.0


@dataclass
class KnapsackProblem:
    """Mô hình bài toán 0/1 Knapsack dùng chung cho toàn bộ pipeline thuật toán."""

    items: list[KnapsackItem]
    capacity: int
    name: str = "Knapsack Instance"
    custom_penalty_factor: float | None = field(default=None, repr=False)
    weights: list[int] = field(init=False)
    values: list[float] = field(init=False)
    ratios: list[float] = field(init=False)
    _base_indices: list[int] = field(init=False, repr=False)
    indices_by_ratio_desc: list[int] = field(init=False)
    indices_by_ratio_asc: list[int] = field(init=False)
    total_possible_weight: int = field(init=False)
    total_possible_value: float = field(init=False)
    max_ratio: float = field(init=False)
    penalty_factor: float = field(init=False)

    def __post_init__(self) -> None:
        self.capacity = max(0, int(self.capacity))
        self.weights = [max(1, int(item.weight)) for item in self.items]
        self.values = [max(0.0, float(item.value)) for item in self.items]
        self.ratios = [
            (v / w if w > 0 else float("inf"))
            for v, w in zip(self.values, self.weights)
        ]
        self._base_indices = list(range(len(self.items)))
        self.indices_by_ratio_desc = sorted(
            self._base_indices,
            key=lambda idx: (self.ratios[idx], self.values[idx]),
            reverse=True,
        )
        self.indices_by_ratio_asc = list(reversed(self.indices_by_ratio_desc))
        self.total_possible_weight = sum(self.weights)
        self.total_possible_value = float(math.fsum(self.values))

        finite_ratios = [r for r in self.ratios if math.isfinite(r)]
        self.max_ratio = max(finite_ratios) if finite_ratios else 1.0
        if self.custom_penalty_factor is not None:
            self.penalty_factor = float(self.custom_penalty_factor)
        else:
            self.penalty_factor = self.max_ratio * 1.5

    @property
    def n(self) -> int:
        return len(self.items)

    # =========================================================================
    # VÙNG CODE CỦA TV1 (HUỲNH TRIẾT) - Nhánh: tv1
    # =========================================================================

    def evaluate(self, solution: list[int]) -> tuple[float, int]:
        """Tính tổng giá trị và tổng trọng lượng của nghiệm nhị phân `solution`."""
        total_value = math.fsum(compress(self.values, solution))
        total_weight = sum(compress(self.weights, solution))
        return float(total_value), int(total_weight)

    def is_feasible(self, solution: list[int]) -> bool:
        """Kiểm tra nghiệm `solution` có hợp lệ không (`total_weight <= self.capacity`)."""
        total_weight = sum(compress(self.weights, solution))
        return total_weight <= self.capacity

    def fitness_with_penalty(
        self,
        solution: list[int],
        penalty_factor: float | None = None,
    ) -> float:
        """Tính hàm mục tiêu có phạt tuyến tính khi vượt quá sức chứa."""
        total_value, total_weight = self.evaluate(solution)
        if total_weight <= self.capacity:
            return total_value

        factor = self.penalty_factor if penalty_factor is None else penalty_factor
        overweight = total_weight - self.capacity
        return float(total_value - factor * overweight)

    def greedy_repair(
        self,
        solution: list[int],
        refill: bool = False,
        rng: random.Random | None = None,
        refill_jitter: float = 0.0,
    ) -> tuple[list[int], float, int]:
        """Sửa nghiệm quá tải thành nghiệm hợp lệ theo chiến lược tham lam tỉ lệ v/w."""
        repaired = list(solution)
        total_weight = sum(compress(self.weights, repaired))

        if total_weight > self.capacity:
            for idx in self.indices_by_ratio_asc:
                if repaired[idx]:
                    repaired[idx] = 0
                    total_weight -= self.weights[idx]
                    if total_weight <= self.capacity:
                        break

        if refill and total_weight < self.capacity:
            for idx in self.indices_by_ratio_desc:
                if not repaired[idx] and total_weight + self.weights[idx] <= self.capacity:
                    if rng is None or refill_jitter <= 0.0 or rng.random() >= refill_jitter:
                        repaired[idx] = 1
                        total_weight += self.weights[idx]

        total_value = math.fsum(compress(self.values, repaired))
        return repaired, float(total_value), int(total_weight)

    def random_feasible_solution(
        self,
        rng: random.Random,
        fill_ratio: float | None = None,
    ) -> tuple[list[int], float, int]:
        """Sinh ngẫu nhiên một nghiệm ban đầu hợp lệ (`total_weight <= self.capacity`)."""
        solution = [0] * self.n
        if self.n == 0 or self.capacity <= 0:
            return solution, 0.0, 0

        if fill_ratio is None:
            ratio = rng.uniform(0.75, 1.0)
        else:
            ratio = max(0.05, min(1.0, float(fill_ratio)))

        target_weight = max(1, int(self.capacity * ratio))
        indices = list(self._base_indices)
        rng.shuffle(indices)

        total_weight = 0
        for idx in indices:
            w = self.weights[idx]
            if total_weight + w <= target_weight:
                solution[idx] = 1
                total_weight += w

        total_value = math.fsum(compress(self.values, solution))
        return solution, float(total_value), int(total_weight)


@dataclass
class OptimizationResult:
    """Kết quả đầu ra chuẩn hóa của mọi thuật toán tối ưu trong dự án."""

    algorithm: str
    best_solution: list[int]
    best_value: float
    total_weight: int
    capacity: int
    runtime_ms: float
    convergence_history: list[float]
    iterations_completed: int

    @property
    def utilization_pct(self) -> float:
        if self.capacity <= 0:
            return 0.0
        return (self.total_weight / self.capacity) * 100.0

    @property
    def selected_count(self) -> int:
        return sum(self.best_solution)

    @property
    def is_feasible(self) -> bool:
        return self.total_weight <= self.capacity

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "best_solution": list(self.best_solution),
            "best_value": self.best_value,
            "total_weight": self.total_weight,
            "capacity": self.capacity,
            "utilization_pct": self.utilization_pct,
            "selected_count": self.selected_count,
            "runtime_ms": self.runtime_ms,
            "convergence_history": list(self.convergence_history),
            "iterations_completed": self.iterations_completed,
        }
