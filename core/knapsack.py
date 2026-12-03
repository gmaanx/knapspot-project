from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any


@dataclass(frozen=True)
class KnapsackItem:
    """Má»™t váº­t pháº©m (hoáº·c má»™t bÃ i hÃ¡t) trong bÃ i toÃ¡n cÃ¡i tÃºi 0/1."""

    id: str
    name: str
    weight: int
    value: float

    @property
    def value_to_weight_ratio(self) -> float:
        return self.value / self.weight if self.weight > 0 else 0.0


@dataclass
class KnapsackProblem:
    """MÃ´ hÃ¬nh bÃ i toÃ¡n 0/1 Knapsack dÃ¹ng chung cho toÃ n bá»™ pipeline thuáº­t toÃ¡n."""

    items: list[KnapsackItem]
    capacity: int
    name: str = "Knapsack Instance"
    weights: list[int] = field(init=False)
    values: list[float] = field(init=False)
    ratios: list[float] = field(init=False)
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
        self.ratios = [v / w for v, w in zip(self.values, self.weights)]
        self.indices_by_ratio_desc = sorted(
            range(len(self.items)),
            key=lambda idx: (self.ratios[idx], self.values[idx]),
            reverse=True,
        )
        self.indices_by_ratio_asc = list(reversed(self.indices_by_ratio_desc))
        self.total_possible_weight = sum(self.weights)
        self.total_possible_value = sum(self.values)
        self.max_ratio = max(self.ratios) if self.ratios else 1.0
        self.penalty_factor = self.max_ratio * 1.25 + 1.0

    @property
    def n(self) -> int:
        return len(self.items)

    # =========================================================================
    # VÃ™NG CODE Cá»¦A TV1 (HUá»²NH TRIáº¾T) - NhÃ¡nh: tv1
    # HoÃ n thiá»‡n 5 phÆ°Æ¡ng thá»©c dÆ°á»›i Ä‘Ã¢y. KhÃ´ng Ä‘á»•i tÃªn hÃ m vÃ  kiá»ƒu tráº£ vá»
    # Ä‘á»ƒ Ä‘áº£m báº£o ghÃ©p ná»‘i tá»± Ä‘á»™ng vá»›i cÃ¡c thuáº­t toÃ¡n cá»§a TV2 vÃ  NhÃ³m trÆ°á»Ÿng.
    # =========================================================================

    def evaluate(self, solution: list[int]) -> tuple[float, int]:
        """TÃ­nh tá»•ng giÃ¡ trá»‹ vÃ  tá»•ng trá»ng lÆ°á»£ng cá»§a nghiá»‡m nhá»‹ phÃ¢n `solution`.

        - Äáº§u vÃ o: `solution` lÃ  danh sÃ¡ch gá»“m n pháº§n tá»­ 0 hoáº·c 1 (1 = chá»n váº­t pháº©m).
        - Äáº§u ra: bá»™ `(total_value, total_weight)` kiá»ƒu `(float, int)`.
        """
        raise NotImplementedError(
            "TV1 (Huá»³nh Triáº¿t) cáº§n hoÃ n thiá»‡n hÃ m evaluate trong core/knapsack.py"
        )

    def is_feasible(self, solution: list[int]) -> bool:
        """Kiá»ƒm tra nghiá»‡m `solution` cÃ³ há»£p lá»‡ khÃ´ng (`total_weight <= self.capacity`)."""
        raise NotImplementedError(
            "TV1 (Huá»³nh Triáº¿t) cáº§n hoÃ n thiá»‡n hÃ m is_feasible trong core/knapsack.py"
        )

    def fitness_with_penalty(
        self,
        solution: list[int],
        penalty_factor: float | None = None,
    ) -> float:
        """TÃ­nh hÃ m má»¥c tiÃªu cÃ³ pháº¡t tuyáº¿n tÃ­nh khi vÆ°á»£t quÃ¡ sá»©c chá»©a.

        - Náº¿u `total_weight <= self.capacity`: tráº£ vá» `total_value`.
        - Náº¿u vÆ°á»£t sá»©c chá»©a: tráº£ vá» `total_value - factor * (total_weight - self.capacity)`,
          trong Ä‘Ã³ `factor = self.penalty_factor if penalty_factor is None else penalty_factor`.
        """
        raise NotImplementedError(
            "TV1 (Huá»³nh Triáº¿t) cáº§n hoÃ n thiá»‡n hÃ m fitness_with_penalty trong core/knapsack.py"
        )

    def greedy_repair(
        self,
        solution: list[int],
        refill: bool = False,
        rng: random.Random | None = None,
        refill_jitter: float = 0.0,
    ) -> tuple[list[int], float, int]:
        """Sá»­a nghiá»‡m quÃ¡ táº£i thÃ nh nghiá»‡m há»£p lá»‡ theo chiáº¿n lÆ°á»£c tham lam tá»‰ lá»‡ v/w.

        Gá»£i Ã½ cÃ¡c bÆ°á»›c:
        1. Táº¡o báº£n sao `repaired = list(solution)` vÃ  tÃ­nh `(total_value, total_weight)`.
        2. Náº¿u `total_weight > self.capacity`: duyá»‡t `idx` theo `self.indices_by_ratio_asc`
           (tá»‰ lá»‡ v/w tháº¥p nháº¥t bá» ra trÆ°á»›c), náº¿u `repaired[idx] == 1` thÃ¬ gÃ¡n vá» `0` vÃ 
           trá»« trá»ng lÆ°á»£ng/giÃ¡ trá»‹ cho tá»›i khi `total_weight <= self.capacity`.
        3. Náº¿u `refill == True` vÃ  `total_weight < self.capacity`: duyá»‡t `idx` theo
           `self.indices_by_ratio_desc` (tá»‰ lá»‡ v/w cao nháº¥t nháº·t trÆ°á»›c); náº¿u váº­t pháº©m chÆ°a chá»n
           vÃ  nhÃ©t vá»«a tÃºi (náº¿u cÃ³ `rng` vÃ  `refill_jitter > 0` chá»‰ nháº·t khi
           `rng.random() >= refill_jitter`) thÃ¬ gÃ¡n `repaired[idx] = 1`.
        4. Tráº£ vá» `(repaired, total_value, total_weight)`.
        """
        raise NotImplementedError(
            "TV1 (Huá»³nh Triáº¿t) cáº§n hoÃ n thiá»‡n hÃ m greedy_repair trong core/knapsack.py"
        )

    def random_feasible_solution(
        self,
        rng: random.Random,
        fill_ratio: float | None = None,
    ) -> tuple[list[int], float, int]:
        """Sinh ngáº«u nhiÃªn má»™t nghiá»‡m ban Ä‘áº§u há»£p lá»‡ (`total_weight <= self.capacity`).

        Gá»£i Ã½ cÃ¡c bÆ°á»›c:
        1. Khá»Ÿi táº¡o `solution = [0] * self.n`. Náº¿u `self.n == 0` hoáº·c `self.capacity <= 0`
           thÃ¬ tráº£ vá» `(solution, 0.0, 0)`.
        2. XÃ¡c Ä‘á»‹nh tá»‰ lá»‡ láº¥p Ä‘áº§y má»¥c tiÃªu: `ratio = rng.uniform(0.45, 0.85)` náº¿u
           `fill_ratio is None`, ngÆ°á»£c láº¡i dÃ¹ng `fill_ratio` (giá»›i háº¡n trong `[0.1, 1.0]`).
           TÃ­nh `target_weight = max(1, int(self.capacity * ratio))`.
        3. XÃ¡o trá»™n ngáº«u nhiÃªn danh sÃ¡ch chá»‰ sá»‘ `indices = list(range(self.n))` báº±ng
           `rng.shuffle(indices)`, duyá»‡t qua vÃ  chá»n váº­t pháº©m náº¿u khÃ´ng vÆ°á»£t `target_weight`.
        4. Tráº£ vá» `(solution, total_value, total_weight)`.
        """
        raise NotImplementedError(
            "TV1 (Huá»³nh Triáº¿t) cáº§n hoÃ n thiá»‡n hÃ m random_feasible_solution trong core/knapsack.py"
        )


@dataclass
class OptimizationResult:
    """Káº¿t quáº£ Ä‘áº§u ra chuáº©n hÃ³a cá»§a má»i thuáº­t toÃ¡n tá»‘i Æ°u trong dá»± Ã¡n."""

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
