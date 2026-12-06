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

    rng = random.Random(cfg.seed)
    n = problem.n

    # 1. Khởi tạo nghiệm ban đầu hợp lệ
    current_solution, current_value, current_weight = problem.random_feasible_solution(rng)
    current_solution = list(current_solution)
    current_fitness = problem.fitness_with_penalty(current_solution)

    # 2. Lưu kỷ lục tốt nhất và khởi tạo nhiệt độ
    best_solution = list(current_solution)
    best_value = current_value
    best_weight = current_weight

    temperature = float(cfg.initial_temp)
    convergence_history: list[float] = []
    iterations_completed = 0

    # 3. Vòng lặp chính của Simulated Annealing
    for iteration in range(1, cfg.max_iterations + 1):
        if cancel_event is not None and cancel_event.is_set():
            break

        iterations_completed = iteration
        candidate = list(current_solution)

        # Sinh nghiệm láng giềng: đảo bit 0 <-> 1, nếu bị quá tải có thể hoán đổi bớt 1 vật phẩm đang chọn
        flip_idx = rng.randrange(n)
        candidate[flip_idx] = 1 - candidate[flip_idx]

        if candidate[flip_idx] == 1:
            selected_others = [i for i, bit in enumerate(candidate) if bit == 1 and i != flip_idx]
            if selected_others and current_weight >= problem.capacity * 0.9:
                drop_idx = rng.choice(selected_others)
                candidate[drop_idx] = 0

        cand_value, cand_weight = problem.evaluate(candidate)
        cand_fitness = problem.fitness_with_penalty(candidate)
        delta = cand_fitness - current_fitness

        # Tiêu chuẩn Metropolis
        if delta >= 0:
            accept = True
        else:
            accept_prob = math.exp(max(-700.0, delta / max(temperature, 1e-12)))
            accept = rng.random() < accept_prob

        if accept:
            current_solution = candidate
            current_value = cand_value
            current_weight = cand_weight
            current_fitness = cand_fitness

            # Cập nhật kỷ lục nếu hợp lệ và tốt hơn
            if current_weight <= problem.capacity and current_value > best_value:
                best_solution = list(current_solution)
                best_value = current_value
                best_weight = current_weight

        # Giảm nhiệt độ và lưu lịch sử hội tụ
        temperature = max(cfg.min_temp, temperature * cfg.cooling_rate)
        convergence_history.append(best_value)

        if progress_callback is not None:
            progress_callback(iteration, cfg.max_iterations, best_value)

    # 4. Đảm bảo nghiệm trả về luôn hợp lệ
    if best_weight > problem.capacity:
        best_solution, best_value, best_weight = problem.greedy_repair(
            best_solution, refill=True, rng=rng
        )

    return OptimizationResult(
        algorithm="Simulated Annealing",
        best_solution=best_solution,
        best_value=best_value,
        total_weight=best_weight,
        capacity=problem.capacity,
        runtime_ms=(time.perf_counter() - start_time) * 1000.0,
        convergence_history=convergence_history or [best_value],
        iterations_completed=iterations_completed,
    )
