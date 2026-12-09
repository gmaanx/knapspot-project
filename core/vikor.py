from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VikorRankingResult:
    """Kết quả xếp hạng thỏa hiệp đa tiêu chí VIKOR (Opricovic & Tzeng; Garg, Thanh & Rizk-Allah, 2022)."""

    s_values: list[float]          # L1-metric: độ hữu dụng nhóm (Group Utility / Manhattan distance to Utopia)
    r_values: list[float]          # L_inf-metric: độ hối tiếc cá nhân cực đại (Individual Regret / Chebyshev)
    q_values: list[float]          # Chỉ số thỏa hiệp tổng hợp Q_j in [0, 1] (nhỏ nhất là tốt nhất)
    ranked_indices: list[int]      # Thứ tự phương án từ Q nhỏ nhất đến lớn nhất
    compromise_index: int          # Chỉ số phương án thỏa hiệp đứng đầu
    acceptable_advantage: bool     # Điều kiện C1: Q_(2) - Q_(1) >= 1 / (M - 1)
    acceptable_stability: bool     # Điều kiện C2: phương án đứng đầu cũng dẫn đầu theo S hoặc R
    compromise_set: list[int]      # Tập nghiệm thỏa hiệp đầy đủ theo quy tắc kiểm định C1 & C2


def compute_vikor_compromise(
    decision_matrix: list[list[float]],
    weights: list[float] | None = None,
    maximize_flags: list[bool] | None = None,
    v_consensus: float = 0.5,
) -> VikorRankingResult:
    """Tính chỉ số thỏa hiệp VIKOR cho M phương án trên K tiêu chí xung đột.

    - decision_matrix: ma trận kích thước M x K (M phương án, K tiêu chí).
    - weights: trọng số tầm quan trọng của K tiêu chí (tự chuẩn hóa về tổng = 1).
    - maximize_flags: True cho tiêu chí lợi ích (càng lớn càng tốt), False cho tiêu chí chi phí (càng nhỏ càng tốt).
    - v_consensus: hệ số chiến lược đồng thuận đa số v in [0, 1] (mặc định v = 0.5 cân bằng L1 và L_inf).
    """
    m = len(decision_matrix)
    if m == 0:
        return VikorRankingResult(
            s_values=[],
            r_values=[],
            q_values=[],
            ranked_indices=[],
            compromise_index=-1,
            acceptable_advantage=False,
            acceptable_stability=False,
            compromise_set=[],
        )

    k = len(decision_matrix[0])
    if m == 1 or k == 0:
        return VikorRankingResult(
            s_values=[0.0],
            r_values=[0.0],
            q_values=[0.0],
            ranked_indices=[0],
            compromise_index=0,
            acceptable_advantage=True,
            acceptable_stability=True,
            compromise_set=[0],
        )

    if weights is None or len(weights) != k:
        w_norm = [1.0 / k] * k
    else:
        raw_w = [max(0.0, float(w)) for w in weights]
        w_sum = sum(raw_w)
        w_norm = [w / w_sum for w in raw_w] if w_sum > 1e-12 else [1.0 / k] * k

    max_flags = (
        list(maximize_flags)
        if (maximize_flags is not None and len(maximize_flags) == k)
        else [True] * k
    )
    nu = max(0.0, min(1.0, float(v_consensus)))

    # Bước 1: Xác định điểm lý tưởng Utopia f_i^* và điểm phản lý tưởng Nadir f_i^-
    f_star: list[float] = []
    f_minus: list[float] = []
    for col in range(k):
        col_vals = [float(decision_matrix[row][col]) for row in range(m)]
        if max_flags[col]:
            f_star.append(max(col_vals))
            f_minus.append(min(col_vals))
        else:
            f_star.append(min(col_vals))
            f_minus.append(max(col_vals))

    # Bước 2: Tính khoảng cách chuẩn hóa L1 (S_j) và L_inf (R_j) tới điểm Utopia
    s_vals: list[float] = []
    r_vals: list[float] = []
    for row in range(m):
        s_acc = 0.0
        r_max = 0.0
        for col in range(k):
            val = float(decision_matrix[row][col])
            denom = abs(f_star[col] - f_minus[col])
            if denom <= 1e-12:
                regret = 0.0
            elif max_flags[col]:
                regret = w_norm[col] * (f_star[col] - val) / denom
            else:
                regret = w_norm[col] * (val - f_star[col]) / denom
            regret = max(0.0, regret)
            s_acc += regret
            if regret > r_max:
                r_max = regret
        s_vals.append(s_acc)
        r_vals.append(r_max)

    # Bước 3: Hợp nhất chỉ số thỏa hiệp Q_j
    s_best, s_worst = min(s_vals), max(s_vals)
    r_best, r_worst = min(r_vals), max(r_vals)
    s_span = s_worst - s_best
    r_span = r_worst - r_best

    q_vals: list[float] = []
    for row in range(m):
        s_term = ((s_vals[row] - s_best) / s_span) if s_span > 1e-12 else 0.0
        r_term = ((r_vals[row] - r_best) / r_span) if r_span > 1e-12 else 0.0
        q_vals.append(nu * s_term + (1.0 - nu) * r_term)

    ranked = sorted(
        range(m),
        key=lambda idx: (round(q_vals[idx], 9), round(s_vals[idx], 9), round(r_vals[idx], 9), idx),
    )
    best_idx = ranked[0]
    second_idx = ranked[1]

    # Bước 4: Kiểm định điều kiện Lợi thế chấp nhận được (C1) và Ổn định chấp nhận được (C2)
    dq = 1.0 / float(m - 1)
    c1_advantage = (q_vals[second_idx] - q_vals[best_idx]) >= (dq - 1e-9)

    best_by_s = min(range(m), key=lambda idx: (round(s_vals[idx], 9), idx))
    best_by_r = min(range(m), key=lambda idx: (round(r_vals[idx], 9), idx))
    c2_stability = (best_idx == best_by_s) or (best_idx == best_by_r)

    comp_set = [best_idx]
    if not c1_advantage:
        for cand_idx in ranked[1:]:
            if q_vals[cand_idx] - q_vals[best_idx] < dq - 1e-9:
                comp_set.append(cand_idx)
            else:
                break
    elif not c2_stability:
        comp_set.append(second_idx)

    return VikorRankingResult(
        s_values=s_vals,
        r_values=r_vals,
        q_values=q_vals,
        ranked_indices=ranked,
        compromise_index=best_idx,
        acceptable_advantage=c1_advantage,
        acceptable_stability=c2_stability,
        compromise_set=comp_set,
    )
