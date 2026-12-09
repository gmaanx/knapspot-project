# KnapSpot — Hệ Thống Tối Ưu Tổ Hợp 0/1 Knapsack & Xếp Danh Sách Nhạc Spotify

Ứng dụng máy tính để bàn phát triển bằng **Python 3.12** và **PySide6 + PyQtGraph** phục vụ học phần **Trí tuệ nhân tạo** tại Đại học Kinh tế TP. Hồ Chí Minh, giải bài toán **0/1 Knapsack** tuyến tính và phi tuyến giảm biên theo nhóm (`Submodular Group Diminishing Returns`) bằng 4 thuật toán Metaheuristic cài đặt thuần từ gốc, đối chiếu trực tiếp với nghiệm tối ưu toàn cục **Quy hoạch động 1 chiều vector hóa SIMD** và **Cận trên thư giãn tuyến tính Dantzig LP**.

---

## 1. Điểm Nhấn Toán Học & Thực Nghiệm Chuẩn Học Thuật

1. **Thuật toán kết hợp chặt không tách rời `SA + Local Beam`** (`core/sa_local_beam.py`):
   - Tích hợp chuỗi bước nhảy nhiệt `Metropolis` đánh giá vi phân bậc $O(1)$ ngay trong từng nhánh của chùm tia $k$, chọn lọc chùm tia theo xác suất `Boltzmann` cộng thưởng khoảng cách `Hamming` và kích hoạt tái nung nhiệt `Reheating` khi chạm ngưỡng đứng yên.
2. **Đối chiếu nghiệm chuẩn `Exact 1D-DP` & Cận trên `Dantzig LP Relaxation`** (`core/exact_oracle.py`):
   - Giải chính xác `Exact OPT` bằng `NumPy SIMD` cho mọi bài toán tách rời tuyến tính trong ngưỡng giả đa thức, tự động chuyển giao sang cận trên thư giãn `Dantzig LP` bậc $O(N)$ khi trọng lượng lớn vượt ngưỡng bộ nhớ hoặc sang cận trên bao lồi kép $U^* = \min(U_{\text{concave}}, U_{\text{linear}})$ khi hàm mục tiêu phi tuyến làm gãy nguyên lý tối ưu con Bellman.
3. **Thiết kế thực nghiệm công bằng & Kiểm định phi tham số** (`services/benchmark.py`):
   - Hỗ trợ đủ 6 lớp dữ liệu chuẩn theo **Pisinger (2005)**: `Uncorrelated`, `Weakly Correlated`, `Strongly Correlated`, `Subset-Sum`, `Inverse Strongly Correlated` và `Large-Weight High Precision`.
   - Khóa ngân sách đánh giá công bằng **`Iso-NFE`** chính xác đến từng lượt gọi hàm mục tiêu và kiểm định ý nghĩa thống kê hai phía **`Wilcoxon Signed-Rank Test`** bằng quy hoạch động phân phối rời rạc chính xác.
4. **Đồ thị hộp trắng `White-Box X-Ray Telemetry`** (`ui/widgets/convergence_chart.py`):
   - Hỗ trợ 4 chế độ trục hoành (`% tiến trình`, `Trục NFE`, `Trục ms`, `Vòng lặp`), đường trần `Exact OPT / Cận LP` và chế độ soi `X-Ray` độ phân tán `Hamming` kèm điểm nổ `Reheating`.
5. **Ứng dụng thực tế `Spotify Time-Boxer` 3 chế độ** (`services/spotify_optimizer.py`, `ui/tabs/spotify_tab.py`):
   - **Một danh sách**: Tối ưu thời lượng mục tiêu với tùy chọn hàm mục tiêu tuyến tính hoặc phi tuyến giảm biên đa dạng ca sĩ (`Submodular` / trần số bài mỗi ca sĩ).
   - **Chọn gu nhạc**: Xấp xỉ đường đánh đổi đa mục tiêu `Pareto` giữa nhạc quen dễ nghe và khám phá nhạc lạ.
   - **Chia nhiều phần**: Đóng gói tối đa $K$ danh sách con rời nhau hoàn toàn ($S_p \cap S_q = \varnothing$) kết hợp tìm kiếm cục bộ cân bằng điểm `Max-Min Fairness`.

---

## 2. Kiến Trúc Mô-đun 3 Tầng Độc Lập

```text
knapspot-project/
├── core/                         # Tầng lõi toán học & thuật toán (độc lập 100% với PySide6)
│   ├── __init__.py               # Giao diện xuất chuẩn của tầng thuật toán
│   ├── knapsack.py               # Mô hình 0/1 Knapsack tuyến tính/phi tuyến, hàm phạt & greedy_repair
│   ├── exact_oracle.py           # Quy hoạch động 1D SIMD chính xác & cận trên Dantzig LP O(N)
│   ├── simulated_annealing.py    # Simulated Annealing đánh giá vi phân lật bit O(1)
│   ├── local_beam.py             # Local Beam Search bảo toàn đa dạng khoảng cách Hamming
│   ├── sa_local_beam.py          # Thuật toán lai kết hợp chặt SA + Local Beam (Metropolis + Boltzmann + Reheating)
│   ├── firefly.py                # Binary Firefly Algorithm ánh xạ Sigmoid & sửa nghiệm có nhiễu
│   └── vikor.py                  # Xếp hạng thỏa hiệp đa tiêu chí VIKOR (L1 Utility + L_inf Regret)
├── services/                     # Tầng dịch vụ thực nghiệm, dữ liệu & tích hợp API
│   ├── __init__.py
│   ├── benchmark.py              # Bộ sinh dữ liệu Pisinger 2005, khóa Iso-NFE & kiểm định Wilcoxon
│   ├── csv_service.py            # Chuyển đổi dữ liệu CSV nhạc & xuất báo cáo thực nghiệm
│   ├── spotify_optimizer.py      # Bộ giải đa mục tiêu Pareto & chia nhiều phần rời nhau Max-Min
│   └── spotify_service.py        # Kết nối Spotify Web API theo chuẩn OAuth 2.0 PKCE
├── ui/                           # Tầng giao diện đa luồng QThread (PySide6 + PyQtGraph)
│   ├── main_window.py            # Cửa sổ chính, điều hướng không gian làm việc & phím tắt
│   ├── theme.py                  # Hệ thống bảng màu, token thị giác & định danh thuật toán
│   ├── animations.py             # Chuyển động mượt tốc độ khung hình cao
│   ├── liquid.py                 # Thẻ thuật toán AlgoVesselCard & thanh chọn phân đoạn
│   ├── tabs/                     # Hai phân hệ chính: benchmark_tab.py & spotify_tab.py
│   └── widgets/                  # Đồ thị hội tụ X-Ray, dải chọn Pareto/Episode & hộp thoại
├── data/
│   └── sample_500_tracks.csv     # Kho dữ liệu mẫu 500 bài hát phục vụ thực nghiệm ngoại tuyến
├── tests/                        # Bộ 20 bài kiểm thử tự động kiểm chứng toán học & luồng thuật toán
│   ├── test_pipeline.py
│   ├── test_hybrid_and_firefly.py
│   └── test_oracle_and_rigor.py
├── main.py                       # Điểm khởi chạy ứng dụng KnapSpot
├── requirements.txt              # Danh sách thư viện phụ thuộc tối giản
└── .env.example                  # Mẫu cấu hình Spotify Client ID & Redirect URI
```

---

## 3. Phân Công Thành Viên Nhóm

| Thành viên | Vai trò | Hạng mục phụ trách chính |
| :--- | :--- | :--- |
| **Đỗ Gia Mẫn** | Nhóm trưởng | Thiết kế kiến trúc 3 tầng, thuật toán lai `core/sa_local_beam.py`, bộ đối chiếu nghiệm chuẩn `core/exact_oracle.py`, tầng `services/`, giao diện `ui/` và bộ kiểm thử tổng hợp |
| **Huỳnh Triết** | Thành viên | Mô hình hóa toán học `core/knapsack.py`, cơ chế sửa nghiệm tham lam, khảo sát `core/local_beam.py` & `core/firefly.py`, biên soạn slide và thuyết trình phần cơ sở lý thuyết |
| **Lê Thiên Đức** | Thành viên | Thuật toán `core/simulated_annealing.py`, chạy thực nghiệm đối sánh đa kịch bản, đối chiếu số liệu thống kê, thiết kế slide và thuyết trình kèm trình diễn trực tiếp ứng dụng |

---

## 4. Hướng Dẫn Cài Đặt & Chạy Kiểm Thử

Khuyến nghị sử dụng **Python 3.10 – 3.12** trong môi trường ảo `.venv`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Chạy toàn bộ 20 bài kiểm thử toán học và đường ống thuật toán:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Khởi chạy giao diện chính thức của ứng dụng **KnapSpot**:

```powershell
.\.venv\Scripts\python.exe main.py
```
