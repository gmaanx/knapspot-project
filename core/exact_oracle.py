from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from core.knapsack import KnapsackProblem

# Ngưỡng không gian trạng thái giả đa thức N * W cho Quy hoạch động 1 chiều (vector hóa SIMD)
MAX_DP_STATES: int = 25_000_000
MAX_DP_CAPACITY: int = 250_000


@dataclass(frozen=True)
class ExactOracleResult:
    """Mốc chuẩn nghiệm tối ưu toàn cục (Exact DP) hoặc cận trên thư giãn tuyến tính Dantzig LP."""

    method: str
    is_exact: bool
    reference_value: float
    dantzig_upper_bound: float
    greedy_baseline_value: float
    greedy_baseline_weight: int
    optimal_weight: int | None
    dp_feasible: bool
    reason_dp_skipped: str
    runtime_ms: float

    def optimality_gap_pct(self, heuristic_value: float) -> float:
        """Tính độ lệch tối ưu (%) so với nghiệm tối ưu toàn cục hoặc cận trên Dantzig LP."""
        if self.reference_value <= 1e-12:
            return 0.0
        gap = (self.reference_value - heuristic_value) / self.reference_value * 100.0
        return max(0.0, float(gap))


def compute_dantzig_bounds(problem: KnapsackProblem) -> tuple[float, int, float]:
    """Tính nghiệm Greedy nguyên và cận trên thư giãn tuyến tính Dantzig (LP Relaxation) trong O(N)."""
    if problem.n == 0 or problem.capacity <= 0:
        return 0.0, 0, 0.0

    cap = problem.capacity
    acc_w = 0
    acc_v = 0.0
    lp_bound = 0.0
    split_reached = False

    group_counts: dict[int, int] = {}
    cap_g = problem.max_per_group
    gids = problem.group_ids
    decay = problem.group_decay

    if problem.is_linear_separable:
        for idx in problem.indices_by_ratio_desc:
            w = problem.weights[idx]
            v = problem.values[idx]
            if acc_w + w <= cap:
                acc_w += w
                acc_v += v
            else:
                if not split_reached:
                    rem = cap - acc_w
                    lp_bound = acc_v + (rem * (v / w) if w > 0 else 0.0)
                    split_reached = True
                # Tiếp tục chèn nguyên cho Greedy baseline
        if not split_reached:
            lp_bound = acc_v
        return float(acc_v), int(acc_w), float(max(acc_v, lp_bound))

    # Trường hợp phi tuyến giảm biên theo nhóm (Submodular / Group-Capped):
    # Kết hợp giao 2 bao lồi cận trên hợp lệ 100% về mặt toán học (U* = min(U_concave, U_linear) >= OPT):
    # (1) U_concave: ghép v_[r]^max * decay^(r-1) với w_(r)^min tăng dần trong từng nhóm (tối đa max_per_group),
    #     bảo đảm tỷ số biên giảm đơn điệu theo r, tổng giá trị >= V_g(S_g) và tổng trọng lượng <= W_g(S_g).
    # (2) U_linear: cận thư giãn tuyến tính Dantzig không giảm biên (do decay <= 1 nên sum(v_i) >= V(S)).
    assert gids is not None
    by_g: dict[int, list[int]] = {}
    for idx in range(problem.n):
        by_g.setdefault(gids[idx], []).append(idx)

    marginal_tokens: list[tuple[float, float, int]] = []
    for gid, idxs in by_g.items():
        vals_desc = sorted((problem.values[i] for i in idxs), reverse=True)
        wts_asc = sorted(problem.weights[i] for i in idxs)
        limit = len(idxs) if cap_g is None else min(len(idxs), cap_g)
        factor = 1.0
        for r_pos in range(limit):
            eff_v = vals_desc[r_pos] * factor
            w_min = max(1, wts_asc[r_pos])
            marginal_tokens.append((eff_v / w_min, eff_v, w_min))
            factor *= decay

    marginal_tokens.sort(key=lambda t: (t[0], t[1]), reverse=True)
    lp_w = 0
    u_concave = 0.0
    for ratio, eff_v, w_min in marginal_tokens:
        if lp_w + w_min <= cap:
            lp_w += w_min
            u_concave += eff_v
        else:
            rem = cap - lp_w
            u_concave += rem * ratio
            break

    # Bao cận tuyến tính Dantzig U_linear
    lin_w = 0
    u_linear = 0.0
    for idx in problem.indices_by_ratio_desc:
        w = problem.weights[idx]
        v = problem.values[idx]
        if lin_w + w <= cap:
            lin_w += w
            u_linear += v
        else:
            rem = cap - lin_w
            u_linear += (rem * (v / w)) if w > 0 else 0.0
            break

    lp_v = min(u_concave, u_linear)

    # Nghiệm tham lam hợp lệ thực tế
    sol = [0] * problem.n
    for idx in problem.indices_by_ratio_desc:
        w = problem.weights[idx]
        if acc_w + w <= cap:
            gid = gids[idx]
            if cap_g is not None and group_counts.get(gid, 0) >= cap_g:
                continue
            sol[idx] = 1
            acc_w += w
            group_counts[gid] = group_counts.get(gid, 0) + 1
    greedy_val, greedy_wt = problem.evaluate(sol)
    return float(greedy_val), int(greedy_wt), float(max(greedy_val, lp_v))


def solve_exact_oracle(
    problem: KnapsackProblem,
    max_dp_states: int = MAX_DP_STATES,
    max_dp_capacity: int = MAX_DP_CAPACITY,
) -> ExactOracleResult:
    """Giải nghiệm tối ưu toàn cục 1D-DP vector hóa SIMD khi khả thi, hoặc trả cận trên Dantzig LP."""
    t0 = time.perf_counter()
    greedy_val, greedy_wt, lp_ub = compute_dantzig_bounds(problem)

    if problem.n == 0 or problem.capacity <= 0:
        return ExactOracleResult(
            method="Trivial Empty Instance",
            is_exact=True,
            reference_value=0.0,
            dantzig_upper_bound=0.0,
            greedy_baseline_value=0.0,
            greedy_baseline_weight=0,
            optimal_weight=0,
            dp_feasible=True,
            reason_dp_skipped="",
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not problem.is_linear_separable:
        return ExactOracleResult(
            method="Cận trên Dantzig phi tuyến (Phá vỡ Bellman DP)",
            is_exact=False,
            reference_value=lp_ub,
            dantzig_upper_bound=lp_ub,
            greedy_baseline_value=greedy_val,
            greedy_baseline_weight=greedy_wt,
            optimal_weight=None,
            dp_feasible=False,
            reason_dp_skipped=(
                "Hàm mục tiêu phụ thuộc tập hợp nhóm làm mất tính tách rời con Bellman của DP"
            ),
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    state_space = problem.n * problem.capacity
    if problem.capacity > max_dp_capacity or state_space > max_dp_states:
        return ExactOracleResult(
            method="Cận trên Dantzig LP O(N) (Vượt ngưỡng giả đa thức DP)",
            is_exact=False,
            reference_value=lp_ub,
            dantzig_upper_bound=lp_ub,
            greedy_baseline_value=greedy_val,
            greedy_baseline_weight=greedy_wt,
            optimal_weight=None,
            dp_feasible=False,
            reason_dp_skipped=(
                f"Không gian trạng thái N×W = {state_space:,} vượt ngưỡng bộ nhớ giả đa thức"
            ),
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Vectorized 1D Dynamic Programming bằng NumPy SIMD (nhanh gấp ~100 lần vòng lặp Python thuần)
    cap = problem.capacity
    dp = np.zeros(cap + 1, dtype=np.float64)
    for w, v in zip(problem.weights, problem.values):
        if w <= cap and v > 0.0:
            np.maximum(dp[w:], dp[:-w] + v, out=dp[w:])

    best_w = int(np.argmax(dp))
    opt_val = float(round(float(dp[best_w]), 6))
    return ExactOracleResult(
        method="Quy hoạch động 1D chính xác (Exact OPT)",
        is_exact=True,
        reference_value=opt_val,
        dantzig_upper_bound=lp_ub,
        greedy_baseline_value=greedy_val,
        greedy_baseline_weight=greedy_wt,
        optimal_weight=best_w,
        dp_feasible=True,
        reason_dp_skipped="",
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
    )
