from __future__ import annotations

from pathlib import Path
import random
import sys

from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.simulated_annealing import SimulatedAnnealingConfig, solve_simulated_annealing
from services.benchmark import generate_synthetic_dataset, run_benchmark_suite
from services.csv_service import build_spotify_knapsack, load_tracks_from_csv

# Cấu hình hiển thị tiếng Việt có dấu ổn định trên cửa sổ dòng lệnh Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class _FallbackKnapsackProblem(KnapsackProblem):
    """Lớp phụ trợ tạm thời để TV2 (Thiên Đức) vẫn chạy thử được main.py khi TV1 chưa gộp code."""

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


def kiem_tra_tv1() -> bool:
    print("\n" + "=" * 68)
    print("PHẦN TV1 (HUỲNH TRIẾT): MÔ HÌNH BÀI TOÁN 0/1 KNAPSACK (core/knapsack.py)")
    print("=" * 68)

    items = [
        KnapsackItem("sp_1", "Bài nhạc A", weight=180, value=92.0),
        KnapsackItem("sp_2", "Bài nhạc B", weight=210, value=85.0),
        KnapsackItem("sp_3", "Bài nhạc C", weight=150, value=88.0),
        KnapsackItem("sp_4", "Bài nhạc D", weight=240, value=60.0),
    ]
    prob = KnapsackProblem(items=items, capacity=360, name="Test TV1")

    try:
        val, wt = prob.evaluate([1, 0, 1, 0])
        hop_le = prob.is_feasible([1, 0, 1, 0])
        phat = prob.fitness_with_penalty([1, 1, 1, 1])
        repaired, r_val, r_wt = prob.greedy_repair([1, 1, 1, 1], refill=True)
        rand_sol, rand_val, rand_wt = prob.random_feasible_solution(random.Random(42))
    except NotImplementedError as exc:
        print(f"  [CHỜ TV1] {exc}")
        return False

    print(f"  * evaluate([1, 0, 1, 0])         -> giá trị = {val:.1f}, trọng lượng = {wt}/{prob.capacity}")
    print(f"  * is_feasible([1, 0, 1, 0])      -> {hop_le}")
    print(f"  * fitness_with_penalty(quá tải)  -> {phat:.2f}")
    print(f"  * greedy_repair([1, 1, 1, 1])    -> giá trị = {r_val:.1f}, trọng lượng = {r_wt}/{prob.capacity}")
    print(f"  * random_feasible_solution(seed) -> giá trị = {rand_val:.1f}, trọng lượng = {rand_wt}/{prob.capacity}")
    print("  => [HOÀN TẤT] Phần core/knapsack.py của TV1 (Huỳnh Triết) hoạt động chuẩn!")
    return True


def kiem_tra_tv2(tv1_ready: bool) -> bool:
    print("\n" + "=" * 68)
    print("PHẦN TV2 (THIÊN ĐỨC): SIMULATED ANNEALING (core/simulated_annealing.py)")
    print("=" * 68)

    raw_prob = generate_synthetic_dataset(n_items=80, seed=42)
    prob: KnapsackProblem = (
        raw_prob
        if tv1_ready
        else _FallbackKnapsackProblem(
            items=raw_prob.items, capacity=raw_prob.capacity, name=raw_prob.name
        )
    )
    if not tv1_ready:
        print("  (Lưu ý: Đang dùng bộ khung tạm cho KnapsackProblem vì TV1 chưa gộp code)")

    cfg = SimulatedAnnealingConfig(
        initial_temp=1000.0, cooling_rate=0.992, max_iterations=500, seed=42
    )
    try:
        res = solve_simulated_annealing(prob, cfg)
    except NotImplementedError as exc:
        print(f"  [CHỜ TV2] {exc}")
        return False

    print(f"  * Thuật toán        : {res.algorithm}")
    print(f"  * Giá trị tốt nhất  : {res.best_value:,.1f}")
    print(f"  * Trọng lượng túi   : {res.total_weight:,} / {res.capacity:,} ({res.utilization_pct:.1f}%)")
    print(f"  * Số vật phẩm chọn  : {res.selected_count} | Hợp lệ: {res.is_feasible}")
    print(f"  * Thời gian chạy    : {res.runtime_ms:.2f} ms ({res.iterations_completed} vòng lặp)")
    print("  => [HOÀN TẤT] Phần core/simulated_annealing.py của TV2 (Thiên Đức) hoạt động chuẩn!")
    return True


def chay_doi_sanh_pipeline(tv1_ready: bool, tv2_ready: bool) -> None:
    print("\n" + "=" * 68)
    print("PHẦN TỔNG HỢP PIPELINE: ĐỐI SÁNH 3 THUẬT TOÁN & DỮ LIỆU 500 BÀI NHẠC")
    print("=" * 68)

    csv_path = Path(__file__).resolve().parent / "data" / "sample_500_tracks.csv"
    tracks = load_tracks_from_csv(csv_path)
    raw_prob, _, _ = build_spotify_knapsack(
        tracks,
        target_minutes=60,
        popularity_weight=0.65,
        recency_weight=0.35,
        dataset_label="Kho 500 bài mẫu",
    )
    prob: KnapsackProblem = (
        raw_prob
        if tv1_ready
        else _FallbackKnapsackProblem(
            items=raw_prob.items, capacity=raw_prob.capacity, name=raw_prob.name
        )
    )

    if tv1_ready and tv2_ready:
        suite = run_benchmark_suite(
            problem=prob,
            sa_config=SimulatedAnnealingConfig(max_iterations=600),
            beam_config=LocalBeamConfig(beam_width=8, max_iterations=150),
            firefly_config=FireflyConfig(population_size=18, max_iterations=90),
            num_runs=3,
            base_seed=42,
        )
        print(f"  Bộ dữ liệu: {suite.dataset_name} ({suite.item_count} bài, giới hạn {suite.capacity}s)")
        for s in suite.summaries:
            danh_hieu = " [DẪN ĐẦU]" if s.is_winner else ""
            print(
                f"  - {s.algorithm:<25} | Tốt nhất: {s.best_value:7.1f} "
                f"| TB: {s.mean_value:7.1f} | Lấp đầy: {s.mean_utilization_pct:5.1f}% "
                f"| {s.avg_runtime_ms:6.1f} ms{danh_hieu}"
            )
    else:
        beam_res = solve_local_beam(prob, LocalBeamConfig(beam_width=8, max_iterations=120, seed=42))
        fa_res = solve_binary_firefly(prob, FireflyConfig(population_size=16, max_iterations=80, seed=42))
        print(f"  Đã nạp thử kho nhạc mẫu: {len(tracks)} bài (giới hạn 60 phút = {prob.capacity}s)")
        print(f"  - Local Beam Search (mẫu)        : điểm = {beam_res.best_value:,.1f} | {beam_res.runtime_ms:.1f} ms")
        print(f"  - Binary Firefly Algorithm (mẫu) : điểm = {fa_res.best_value:,.1f} | {fa_res.runtime_ms:.1f} ms")
        print("  => Sau khi TV1 và TV2 gộp nhánh vào main, bảng đối sánh đủ 3 thuật toán sẽ tự động kích hoạt!")


def main() -> None:
    print("KHỞI CHẠY BỘ KHUNG KIỂM THỬ PIPELINE DỰ ÁN KNAPSPOT")
    tv1_ok = kiem_tra_tv1()
    tv2_ok = kiem_tra_tv2(tv1_ok)
    chay_doi_sanh_pipeline(tv1_ok, tv2_ok)
    print("\n" + "=" * 68)
    print("Gợi ý tự chấm điểm chi tiết bằng unittest:")
    print("  * TV1 (Huỳnh Triết) : python -m unittest tests.test_pipeline.TestTV1HuynhTriet -v")
    print("  * TV2 (Thiên Đức)   : python -m unittest tests.test_pipeline.TestTV2ThienDuc -v")
    print("=" * 68)


if __name__ == "__main__":
    main()
