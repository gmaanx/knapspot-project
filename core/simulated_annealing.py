from __future__ import annotations

from dataclasses import dataclass
import math
import random
from threading import Event
import time
from typing import Callable

from core.knapsack import KnapsackProblem, OptimizationResult

ProgressCallback = Callable[[int, int, float], None]


@dataclass(frozen=True)
class SimulatedAnnealingConfig:
    """Bá»™ siÃªu tham sá»‘ cáº¥u hÃ¬nh cho thuáº­t toÃ¡n TÃ´i luyá»‡n mÃ´ phá»ng (Simulated Annealing)."""

    initial_temp: float = 1000.0
    cooling_rate: float = 0.992
    min_temp: float = 1e-3
    max_iterations: int = 800
    seed: int | None = None


def solve_simulated_annealing(
    problem: KnapsackProblem,
    config: SimulatedAnnealingConfig | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> OptimizationResult:
    """Giáº£i bÃ i toÃ¡n 0/1 Knapsack báº±ng thuáº­t toÃ¡n Simulated Annealing (SA).

    Nhiá»‡m vá»¥ cá»§a TV2 (ThiÃªn Äá»©c) - NhÃ¡nh: tv2.
    KhÃ´ng Ä‘á»•i tÃªn hÃ m, tham sá»‘ Ä‘áº§u vÃ o vÃ  kiá»ƒu tráº£ vá» `OptimizationResult`.
    """
    cfg = config or SimulatedAnnealingConfig()
    start_time = time.perf_counter()

    # TrÆ°á»ng há»£p biÃªn khi bÃ i toÃ¡n rá»—ng hoáº·c sá»©c chá»©a báº±ng 0
    if problem.n == 0 or problem.capacity <= 0:
        return OptimizationResult(
            algorithm="Simulated Annealing",
            best_solution=[0] * problem.n,
            best_value=0.0,
            total_weight=0,
            capacity=problem.capacity,
            runtime_ms=(time.perf_counter() - start_time) * 1000.0,
            convergence_history=[0.0],
            iterations_completed=0,
        )

    # =========================================================================
    # VÃ™NG CODE Cá»¦A TV2 (THIÃŠN Äá»¨C) - NhÃ¡nh: tv2
    # Gá»£i Ã½ luá»“ng cÃ i Ä‘áº·t chuáº©n:
    # 1. Khá»Ÿi táº¡o bá»™ sinh sá»‘ ngáº«u nhiÃªn `rng = random.Random(cfg.seed)` vÃ  láº¥y nghiá»‡m
    #    khá»Ÿi Ä‘áº§u há»£p lá»‡ tá»« `problem.random_feasible_solution(rng)`.
    # 2. LÆ°u ká»· lá»¥c tá»‘t nháº¥t (`best_solution`, `best_value`, `best_weight`) vÃ 
    #    khá»Ÿi táº¡o nhiá»‡t Ä‘á»™ `temperature = cfg.initial_temp`, máº£ng `convergence_history = []`.
    # 3. Láº·p `iteration` tá»« 1 Ä‘áº¿n `cfg.max_iterations`:
    #    - Náº¿u `cancel_event is not None and cancel_event.is_set(): break`.
    #    - Sinh nghiá»‡m lÃ¡ng giá»ng báº±ng cÃ¡ch chá»n ngáº«u nhiÃªn 1 vá»‹ trÃ­ `flip_idx` Ä‘á»ƒ Ä‘áº£o bit
    #      0 <-> 1 (náº¿u thÃªm vÃ o bá»‹ quÃ¡ táº£i cÃ³ thá»ƒ hoÃ¡n Ä‘á»•i bá»›t 1 váº­t pháº©m Ä‘ang chá»n).
    #    - TÃ­nh Ä‘á»™ lá»‡ch hÃ m pháº¡t `delta = candidate_fitness - current_fitness`.
    #    - TiÃªu chuáº©n Metropolis: cháº¥p nháº­n nghiá»‡m má»›i náº¿u `delta >= 0` hoáº·c
    #      `rng.random() < math.exp(max(-700.0, delta / temperature))`.
    #    - Náº¿u nghiá»‡m hiá»‡n táº¡i há»£p lá»‡ (`weight <= problem.capacity`) vÃ  `value > best_value`,
    #      cáº­p nháº­t `best_solution`, `best_value`, `best_weight`.
    #    - Giáº£m nhiá»‡t: `temperature = max(cfg.min_temp, temperature * cfg.cooling_rate)`,
    #      ghi `best_value` vÃ o `convergence_history`, gá»i `progress_callback` Ä‘á»‹nh ká»³ náº¿u cÃ³.
    # 4. Äáº£m báº£o nghiá»‡m tá»‘t nháº¥t há»£p lá»‡ vÃ  tráº£ vá» `OptimizationResult(algorithm="Simulated Annealing", ...)`.
    # =========================================================================

    raise NotImplementedError(
        "TV2 (ThiÃªn Äá»©c) cáº§n hoÃ n thiá»‡n hÃ m solve_simulated_annealing trong core/simulated_annealing.py"
    )
