from __future__ import annotations

from dataclasses import dataclass, field
from itertools import compress
import math
import random
from typing import Any


@dataclass(frozen=True)
class KnapsackItem:
    """Một phần tử (vật phẩm hoặc bài hát) trong bài toán tối ưu cái túi 0/1."""

    id: str
    name: str
    weight: int
    value: float

    @property
    def value_to_weight_ratio(self) -> float:
        return self.value / self.weight if self.weight > 0 else 0.0


@dataclass
class KnapsackProblem:
    """Mô hình bài toán 0/1 Knapsack hỗ trợ cả hàm mục tiêu tuyến tính và phi tuyến theo nhóm."""

    items: list[KnapsackItem]
    capacity: int
    name: str = "Knapsack Instance"
    custom_penalty_factor: float | None = field(default=None, repr=False)
    group_ids: list[int] | None = field(default=None, repr=False)
    group_decay: float = field(default=1.0, repr=False)
    max_per_group: int | None = field(default=None, repr=False)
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
        self.group_decay = max(0.05, min(1.0, float(self.group_decay)))
        if self.group_ids is not None and len(self.group_ids) != len(self.items):
            raise ValueError("group_ids length must match items length")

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

    @property
    def is_linear_separable(self) -> bool:
        """Trả về True nếu hàm mục tiêu cộng tuyến tính độc lập (thỏa nguyên lý tối ưu Bellman)."""
        if self.group_ids is None:
            return True
        return self.group_decay >= 0.999999 and self.max_per_group is None

    def evaluate(self, solution: list[int]) -> tuple[float, int]:
        """Tính tổng giá trị (tuyến tính hoặc phi tuyến giảm biên theo nhóm) và tổng trọng lượng."""
        total_weight = sum(compress(self.weights, solution))
        if self.is_linear_separable:
            total_value = math.fsum(compress(self.values, solution))
            return float(total_value), int(total_weight)

        assert self.group_ids is not None
        decay = self.group_decay
        cap_g = self.max_per_group
        by_group: dict[int, list[float]] = {}
        for idx, bit in enumerate(solution):
            if bit:
                gid = self.group_ids[idx]
                bucket = by_group.get(gid)
                if bucket is None:
                    by_group[gid] = [self.values[idx]]
                else:
                    bucket.append(self.values[idx])

        total_value = 0.0
        for g_vals in by_group.values():
            if len(g_vals) > 1:
                g_vals.sort(reverse=True)
            factor = 1.0
            for rank_idx, v in enumerate(g_vals):
                if cap_g is not None and rank_idx >= cap_g:
                    # Vượt trần số bài/nhóm không sinh thêm điểm biên
                    break
                total_value += v * factor
                factor *= decay
        return float(total_value), int(total_weight)

    def is_feasible(self, solution: list[int]) -> bool:
        """Kiểm tra nghiệm nhị phân có thỏa mãn ràng buộc sức chứa không."""
        total_weight = sum(compress(self.weights, solution))
        if total_weight > self.capacity:
            return False
        if self.max_per_group is not None and self.group_ids is not None:
            counts: dict[int, int] = {}
            for idx, bit in enumerate(solution):
                if bit:
                    gid = self.group_ids[idx]
                    c = counts.get(gid, 0) + 1
                    if c > self.max_per_group:
                        return False
                    counts[gid] = c
        return True

    def fitness_with_penalty(
        self,
        solution: list[int],
        penalty_factor: float | None = None,
    ) -> float:
        """Tính giá trị hàm thích nghi kèm phạt tuyến tính khi vượt quá sức chứa."""
        total_value, total_weight = self.evaluate(solution)
        factor = self.penalty_factor if penalty_factor is None else penalty_factor
        penalty = 0.0
        if total_weight > self.capacity:
            penalty += factor * (total_weight - self.capacity)
        if self.max_per_group is not None and self.group_ids is not None:
            counts: dict[int, int] = {}
            overflow_items = 0
            for idx, bit in enumerate(solution):
                if bit:
                    gid = self.group_ids[idx]
                    c = counts.get(gid, 0) + 1
                    counts[gid] = c
                    if c > self.max_per_group:
                        overflow_items += 1
            if overflow_items > 0:
                penalty += overflow_items * (self.max_ratio * 25.0 + 25.0)
        return float(total_value - penalty)

    def greedy_repair(
        self,
        solution: list[int],
        refill: bool = False,
        rng: random.Random | None = None,
        refill_jitter: float = 0.0,
    ) -> tuple[list[int], float, int]:
        """Sửa nghiệm vi phạm ràng buộc về miền hợp lệ theo hai pha tháo tải và chèn bù."""
        repaired = list(solution)
        total_weight = sum(compress(self.weights, repaired))

        # Pha 0 (nếu bật trần số phần tử mỗi nhóm): tháo bớt các phần tử dư trong cùng nhóm
        if self.max_per_group is not None and self.group_ids is not None:
            group_members: dict[int, list[int]] = {}
            for idx, bit in enumerate(repaired):
                if bit:
                    gid = self.group_ids[idx]
                    group_members.setdefault(gid, []).append(idx)
            for members in group_members.values():
                if len(members) > self.max_per_group:
                    members.sort(
                        key=lambda i: (self.ratios[i], self.values[i]),
                        reverse=True,
                    )
                    for drop_i in members[self.max_per_group :]:
                        repaired[drop_i] = 0
                        total_weight -= self.weights[drop_i]

        # Pha 1: tháo dần phần tử tỷ suất thấp nhất cho tới khi không còn quá tải
        if total_weight > self.capacity:
            for idx in self.indices_by_ratio_asc:
                if repaired[idx]:
                    repaired[idx] = 0
                    total_weight -= self.weights[idx]
                    if total_weight <= self.capacity:
                        break

        # Pha 2: chèn bù phần tử tỷ suất cao vào phần dung lượng trống còn dư
        if refill and total_weight < self.capacity:
            group_counts: dict[int, int] = {}
            if self.max_per_group is not None and self.group_ids is not None:
                for idx, bit in enumerate(repaired):
                    if bit:
                        gid = self.group_ids[idx]
                        group_counts[gid] = group_counts.get(gid, 0) + 1

            for idx in self.indices_by_ratio_desc:
                if not repaired[idx] and total_weight + self.weights[idx] <= self.capacity:
                    if self.max_per_group is not None and self.group_ids is not None:
                        gid = self.group_ids[idx]
                        if group_counts.get(gid, 0) >= self.max_per_group:
                            continue
                    if rng is None or refill_jitter <= 0.0 or rng.random() >= refill_jitter:
                        repaired[idx] = 1
                        total_weight += self.weights[idx]
                        if self.max_per_group is not None and self.group_ids is not None:
                            gid = self.group_ids[idx]
                            group_counts[gid] = group_counts.get(gid, 0) + 1

        total_value, total_weight = self.evaluate(repaired)
        return repaired, float(total_value), int(total_weight)

    def random_feasible_solution(
        self,
        rng: random.Random,
        fill_ratio: float | None = None,
    ) -> tuple[list[int], float, int]:
        """Sinh ngẫu nhiên một cấu hình nghiệm ban đầu nằm trong miền hợp lệ."""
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
        group_counts: dict[int, int] = {}
        for idx in indices:
            w = self.weights[idx]
            if total_weight + w <= target_weight:
                if self.max_per_group is not None and self.group_ids is not None:
                    gid = self.group_ids[idx]
                    if group_counts.get(gid, 0) >= self.max_per_group:
                        continue
                    group_counts[gid] = group_counts.get(gid, 0) + 1
                solution[idx] = 1
                total_weight += w

        total_value, total_weight = self.evaluate(solution)
        return solution, float(total_value), int(total_weight)


@dataclass
class OptimizationResult:
    """Kết quả đầu ra chuẩn hóa kèm telemetry hội tụ, NFE và độ đa dạng của mọi thuật toán."""

    algorithm: str
    best_solution: list[int]
    best_value: float
    total_weight: int
    capacity: int
    runtime_ms: float
    convergence_history: list[float]
    iterations_completed: int
    nfe: int = 0
    nfe_history: list[int] = field(default_factory=list)
    time_history_ms: list[float] = field(default_factory=list)
    diversity_history: list[float] = field(default_factory=list)
    temperature_history: list[float] = field(default_factory=list)
    reheat_iterations: list[int] = field(default_factory=list)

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
            "nfe": self.nfe,
            "nfe_history": list(self.nfe_history),
            "time_history_ms": list(self.time_history_ms),
            "diversity_history": list(self.diversity_history),
            "temperature_history": list(self.temperature_history),
            "reheat_iterations": list(self.reheat_iterations),
        }
