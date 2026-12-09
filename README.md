# KnapSpot — Ứng Dụng Thuật Toán Simulated Annealing Kết Hợp Local Beam Search Và Firefly Algorithm Cho Bài Toán 0/1 Knapsack

[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GUI PySide6](https://img.shields.io/badge/GUI-PySide6%20%2B%20PyQtGraph-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-20%2F20%20Passing-22C55E)](#5-hướng-dẫn-cài-đặt-kiểm-thử--khởi-chạy)

**KnapSpot** là hệ thống phần mềm tối ưu tổ hợp đa luồng xây dựng bằng **Python** và **PySide6 + PyQtGraph**, giải quyết bài toán **0/1 Knapsack** tuyến tính và phi tuyến giảm biên theo nhóm (`Submodular Group Diminishing Returns`) cùng ứng dụng xếp danh sách nhạc theo khung thời lượng **Spotify Time-Boxer**. Toàn bộ các thuật toán tối ưu, bộ giải đối chứng quy hoạch động và kiểm định thống kê trong dự án đều được nhóm **tự cài đặt từ đầu**, không sử dụng thư viện giải tối ưu hay thống kê đóng gói sẵn.

- **Học phần**: Trí Tuệ Nhân Tạo — HKD2026
- **Trường / Khoa**: Trường Công nghệ và Thiết kế — Đại học Kinh tế TP. Hồ Chí Minh (UEH)
- **Chuyên ngành**: Khoa học máy tính — Khóa K51
- **Giảng viên hướng dẫn**: TS. Đặng Ngọc Hoàng Thành

---

## 1. Điểm Nhấn Thuật Toán & Thực Nghiệm Khoa Học

1. **Mô hình kết hợp chặt không tách rời `SA + Local Beam`** (`core/sa_local_beam.py`):
   - Nhúng trực tiếp chuỗi bước nhảy nhiệt `Metropolis` đánh giá láng giềng vi phân $O(1)$ vào từng nhánh mở rộng của chùm $k$ trạng thái.
   - Kết hợp bộ ước lượng nhiệt độ khởi tạo thích ứng bất biến tỷ lệ $T_0^* = -\Delta_{\text{tb}} / \ln p_0$ theo nguyên lý Ben-Ameur (2004), chọn lọc chùm theo trọng số `Boltzmann` cộng thưởng khoảng cách `Hamming` và cơ chế tái nung nhiệt `Reheating` khi chùm tia trì trệ.
2. **Thuật toán quần thể `Binary Firefly Algorithm`** (`core/firefly.py`):
   - Chuẩn hóa khoảng cách bình phương theo số chiều $1/N$ giúp bán kính quan sát $r_0 = 1/\sqrt{\gamma}$ ổn định từ $N = 50$ tới $N = 1.000$.
   - Rời rạc hóa qua hàm truyền `Sigmoid` dịch tâm khởi tạo `Logit` theo tỷ lệ sức chứa $p_0 = W / \sum w_i$, kết hợp thủ tục sửa nghiệm hai chiều `greedy_repair` tuyến tính $O(N)$ và phản hồi ngược tọa độ.
3. **Bộ đối chứng nghiệm tối ưu toàn cục `Exact OPT` & Cận trên `Dantzig LP`** (`core/exact_oracle.py`):
   - Giải nghiệm chính xác toàn cục `Exact OPT` bằng quy hoạch động một chiều vector hóa `NumPy SIMD` khi bài toán tách biến tuyến tính và $N \cdot W \le 2,5 \times 10^7$.
   - Tự động chuyển giao sang cận trên thư giãn tuyến tính `Dantzig LP` bậc $O(N)$ trên họ dữ liệu trọng lượng cực lớn `Large-Weight` ($W > 10^8$) hoặc giao hai bao lồi — lõm phi tuyến khi hàm mục tiêu dưới mô-đun phá vỡ nguyên lý con tối ưu độc lập của Bellman.
4. **Thực nghiệm chuẩn Pisinger (2005), khóa ngân sách `Iso-NFE` & kiểm định `Wilcoxon`** (`services/benchmark.py`):
   - Tích hợp đủ 6 họ dữ liệu chuẩn: `Uncorrelated`, `Weakly Correlated`, `Strongly Correlated`, `Subset-Sum`, `Inverse Strongly Correlated` và `Large-Weight`.
   - Hỗ trợ khóa cứng ngân sách đánh giá hàm mục tiêu công bằng `Iso-NFE` tới từng đơn vị và tính giá trị $p$-value hai phía chính xác của kiểm định phi tham số `Wilcoxon Signed-Rank Test` bằng phân phối rời rạc quy hoạch động.
5. **Ứng dụng thực tế `Spotify Time-Boxer` & Xếp hạng thỏa hiệp đa tiêu chí `VIKOR`** (`core/vikor.py`, `services/spotify_optimizer.py`):
   - **Một danh sách**: Xếp playlist khớp khung thời lượng mục tiêu với tùy chọn hàm mục tiêu tuyến tính hoặc phi tuyến giảm biên đa dạng ca sĩ ($\gamma_{\text{art}} = 0,72$ / giới hạn số bài mỗi ca sĩ).
   - **Chọn gu nhạc**: Xấp xỉ biên đánh đổi hai mục tiêu `Pareto` giữa nhạc quen và nhạc mới lạ, tự động chấm chỉ số thỏa hiệp đa tiêu chí `VIKOR` ($L_1$ Group Utility $S_j$ & $L_\infty$ Individual Regret $R_j$) theo Opricovic & Tzeng (2004) để chỉ định phương án tối ưu `★ VIKOR`.
   - **Chia nhiều phần**: Phân rã toàn bộ kho nhạc thành $K$ danh sách phát rời nhau hoàn toàn ($S_p \cap S_q = \varnothing$) không trùng bài và hoán đổi cục bộ cân bằng sàn `Max-Min`.

---

## 2. Cấu Trúc Thư Mục Dự Án (Kiến Trúc 3 Tầng)

```text
knapspot-project/
├── core/                              # Tầng lõi toán học & thuật toán (độc lập hoàn toàn với giao diện)
│   ├── __init__.py                    # Giao diện xuất chuẩn của tầng core
│   ├── knapsack.py                    # Lớp KnapsackItem, KnapsackProblem (tuyến tính & Submodular), hàm phạt & greedy_repair O(N)
│   ├── simulated_annealing.py         # Simulated Annealing đánh giá vi phân O(1) & nhiệt độ thích ứng Ben-Ameur T0*
│   ├── local_beam.py                  # Local Beam Search sinh láng giềng vi phân O(1) & đo độ phân tán Hamming
│   ├── sa_local_beam.py               # Mô hình kết hợp chặt không tách rời SA + Local Beam (Metropolis + Boltzmann + Reheating)
│   ├── firefly.py                     # Binary Firefly Algorithm chuẩn hóa 1/N, hàm truyền Sigmoid dịch tâm Logit
│   ├── exact_oracle.py                # Quy hoạch động 1D SIMD chính xác (Exact OPT) & cận trên Dantzig LP O(N)
│   └── vikor.py                       # Xếp hạng thỏa hiệp đa tiêu chí VIKOR (S_j, R_j, Q_j & điều kiện Opricovic C1, C2)
├── services/                          # Tầng dịch vụ thực nghiệm, dữ liệu CSV & tích hợp Spotify Web API
│   ├── __init__.py
│   ├── benchmark.py                   # Sinh 6 họ dữ liệu Pisinger, khóa Iso-NFE, kiểm định Wilcoxon & chỉ số VIKOR Q
│   ├── csv_service.py                 # Đọc/xuất CSV nhạc, gom nhóm nghệ sĩ chính & xuất bảng thực nghiệm
│   ├── spotify_optimizer.py           # Bộ giải biên Pareto gắn VIKOR & phân rã K danh sách rời nhau Max-Min
│   └── spotify_service.py             # Xác thực Spotify OAuth 2.0 PKCE phía máy khách & tải/lưu playlist phân trang
├── ui/                                # Tầng giao diện đa luồng QThread (PySide6 + PyQtGraph)
│   ├── main_window.py                 # Cửa sổ chính, thanh điều hướng phân hệ & quản lý vòng đời luồng nền
│   ├── theme.py                       # Bảng màu giao diện, định danh thuật toán & kiểu chữ hiển thị
│   ├── animations.py                  # Thành phần bảng dữ liệu, nút tương tác & thanh tiến trình mượt
│   ├── liquid.py                      # Thẻ kết quả thuật toán AlgoVesselCard & thanh chọn phân đoạn LiquidSegmented
│   ├── tabs/
│   │   ├── benchmark_tab.py           # Phân hệ Đối sánh thuật toán (6 họ Pisinger, Iso-NFE, Wilcoxon, Leaderboard)
│   │   └── spotify_tab.py             # Phân hệ Spotify Time-Boxer (3 chế độ xếp nhạc, đa dạng ca sĩ, đồng bộ Spotify)
│   └── widgets/
│       ├── convergence_chart.py       # Đồ thị hội tụ trần Exact OPT, 4 chế độ trục hoành & soi hộp trắng X-Ray Hamming
│       ├── spotify_modes.py           # Đồ thị tương tác biên Pareto gắn huy hiệu ★ VIKOR & dải chọn phần nhạc
│       ├── spotify_setup.py           # Hộp thoại cấu hình nhanh Spotify Client ID (OAuth 2.0 PKCE)
│       ├── chrome.py                  # Khung hộp thoại & thẻ giao diện dùng chung
│       └── elided_label.py            # Nhãn văn bản tự động co giãn chống tràn khung
├── data/
│   └── sample_500_tracks.csv          # Kho dữ liệu mẫu 500 bài hát (33 giờ 01 phút) phục vụ chạy thử nghiệm ngay
├── docs/
│   └── knapspot_architecture.drawio   # Sơ đồ kiến trúc phân tầng 3 lớp gốc định dạng draw.io
├── tests/                             # Bộ 20 bài kiểm thử đơn vị tự động (unittest)
│   ├── test_pipeline.py               # Kiểm thử mô hình KnapsackProblem & Simulated Annealing
│   ├── test_hybrid_and_firefly.py     # Kiểm thử Local Beam Search, SA + Local Beam & Binary Firefly Algorithm
│   └── test_oracle_and_rigor.py       # Kiểm thử Exact OPT 1D-DP, Dantzig LP, Adaptive T0*, Iso-NFE, Wilcoxon & VIKOR
├── main.py                            # Điểm khởi chạy chính của ứng dụng KnapSpot
├── requirements.txt                   # Danh sách thư viện phụ thuộc
└── .env.example                       # Mẫu biến môi trường cho kết nối Spotify OAuth 2.0 PKCE
```

---

## 3. Phân Công Nhiệm Vụ Các Thành Viên

Dự án được phát triển theo quy trình phân nhánh độc lập trên Git (`tv1`, `tv2`, `main`) và kiểm định tự động qua bộ 20 bài `unittest` trước khi hợp nhất, đồng bộ hoàn toàn với **Bảng P.1 (Phụ lục C)** trong quyển báo cáo:

| Thành viên | Hạng mục phụ trách | Nội dung công việc thực hiện và sản phẩm bàn giao |
| :--- | :--- | :--- |
| **Huỳnh Triết**<br>Thành viên 1 | Nhánh `tv1`<br>`core/knapsack.py`<br>Slide & Thuyết trình | Xây dựng lớp `KnapsackItem`, `KnapsackProblem`, hàm mục tiêu tuyến tính và dưới mô-đun phi tuyến theo nhóm cùng các phương thức `evaluate`, `is_feasible`, `fitness_with_penalty`, `greedy_repair` hai chiều $O(N)$ và `random_feasible_solution`; hoàn thiện kiểm thử nền tảng và soạn Chương 1. Đồng phụ trách thiết kế bộ Slide báo cáo và trực tiếp thuyết trình phần mô hình bài toán, thực nghiệm, kết luận khi bảo vệ đồ án. |
| **Lê Thiên Đức**<br>Thành viên 2 | Nhánh `tv2`<br>`core/simulated_annealing.py`<br>Slide, Thuyết trình & Demo | Cài đặt từ đầu thuật toán Simulated Annealing trong `solve_simulated_annealing`, đánh giá láng giềng vi phân $O(1)$, bộ ước lượng nhiệt độ thích ứng bất biến tỷ lệ `estimate_adaptive_initial_temp`, tiêu chuẩn Metropolis và lịch giảm nhiệt hình học; hoàn thiện kiểm thử đơn vị và soạn Mục 2.1.1. Đồng phụ trách thiết kế bộ Slide báo cáo, trực tiếp thuyết trình cơ chế thuật toán và thao tác chạy Live Demo phần mềm khi bảo vệ đồ án. |
| **Đỗ Gia Mẫn**<br>MSSV: `31251021092`<br>Nhóm trưởng | Nhánh `main`<br>`core/local_beam.py`<br>`core/sa_local_beam.py`<br>`core/firefly.py`<br>`core/exact_oracle.py`<br>`core/vikor.py`<br>`services/`, `ui/` & Báo cáo | Thiết kế kiến trúc tổng thể hệ thống, cài đặt từ đầu Local Beam Search, mô hình kết hợp không tách rời SA + Local Beam, Binary Firefly Algorithm, bộ đối chứng `Exact OPT` quy hoạch động 1D kèm cận trên Dantzig LP và mô hình xếp hạng thỏa hiệp đa tiêu chí VIKOR. Xây dựng sáu họ dữ liệu Pisinger, kiểm định thống kê `Wilcoxon`, tầng dịch vụ Spotify OAuth 2.0 PKCE phân trang, giao diện đa luồng PySide6 kèm đồ thị `X-Ray` Hamming, kịch bản thực nghiệm Chương 3 và biên tập quyển báo cáo tổng hợp. |

---

## 4. Tóm Tắt Một Số Kết Quả Thực Nghiệm Tiêu Biểu (`base_seed = 42`)

| Kịch bản thực nghiệm | Trần đối chứng | Kết quả nổi bật |
| :--- | :--- | :--- |
| **Pisinger Strongly Correlated** ($N = 500, W = 13.345$, 10 lượt) | `Exact OPT = 21.945,0` | **`SA + Local Beam` dẫn đầu tuyệt đối**: `Best = 21.745,0` (khớp kín `13.345/13.345`), `Mean = 21.720,0 ± 16,67` (`Lệch OPT = 1,03%`), lượt thấp nhất `21.695,0` vẫn vượt đỉnh `21.690,0` của `Local Beam Search` đơn lẻ với **`Wilcoxon p = 0,0020`**. |
| **Pisinger Large-Weight** ($N = 200, W = 103.261.259$, 10 lượt) | `Dantzig LP = 137.961.916,8` *(vượt ngưỡng bộ nhớ DP)* | **`SA + Local Beam` (kèm `Adaptive T₀*`) thắng tuyệt đối**: `Mean = 137.208.803,5` (`Lệch LP = 0,55%`), vượt cả 3 thuật toán đối chứng với **`Wilcoxon p = 0,0020`**. |
| **Khóa ngân sách công bằng `Iso-NFE = 25.000`** ($N = 200$, Strongly Correlated) | `Exact OPT = 8.828,0` | **`SA + Local Beam` thắng kép cả điểm số lẫn thỏa hiệp VIKOR**: `Mean = 8.758,0 ± 10,54` (`Lệch OPT = 0,79%`, `VIKOR Q = 0,000`) trong `358,97 ms` — nhanh gấp **20,7 lần** `Binary Firefly` ở cùng đúng `25.000 NFE`. |
| **Spotify Time-Boxer 60 phút** (`500` bài hát, $W = 3.600\text{s}$) | Tuyến tính: `OPT = 2.047,54`<br>Phi tuyến $\gamma_{\text{art}} = 0,72$: `LP = 2.052,77` | **Tuyến tính**: `Binary Firefly` chạm đúng đỉnh toàn cục `2.047,54` (**`Lệch OPT = 0,00%`**, `59:59 / 60:00`).<br>**Phi tuyến đa dạng ca sĩ**: `SA + Local Beam` đạt `Best = 1.972,86` (`seed = 42`: `1.970,22`), chọn **22 bài thuộc đúng 22 ca sĩ khác nhau (đa dạng nghệ sĩ 100%)**.<br>**Biên Pareto & Chia phần**: `VIKOR` tự động chỉ định nghiệm thỏa hiệp `Q = 0,000` (`25 bài · 19 ca sĩ · 60:00/60:00`); chế độ `Chia nhiều phần` phân rã kho nhạc thành **33 danh sách phát rời nhau** không trùng bài. |

---

## 5. Hướng Dẫn Cài Đặt, Kiểm Thử & Khởi Chạy

### Yêu cầu hệ thống
- **Python**: Phiên bản `3.10` trở lên (khuyến nghị **Python 3.12**).
- **Hệ điều hành**: Windows 10/11, macOS hoặc Linux.

### Bước 1: Tải kho mã nguồn & khởi tạo môi trường ảo `.venv`

**Trên Windows (PowerShell):**
```powershell
git clone https://github.com/gmaanx/knapspot-project.git
cd knapspot-project
py -3.12 -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

**Trên macOS / Linux:**
```bash
git clone https://github.com/gmaanx/knapspot-project.git
cd knapspot-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy bộ 20 bài kiểm thử tự động (`unittest`)

**Trên Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Trên macOS / Linux:**
```bash
python -m unittest discover -s tests -v
```
*(Toàn bộ 20/20 bài kiểm thử từ mô hình cơ sở, 4 bộ giải tối ưu, `Exact OPT 1D-DP`, cận `Dantzig LP`, `Iso-NFE`, kiểm định `Wilcoxon` tới `VIKOR` hoàn tất trong khoảng 2 giây).*

### Bước 3: Khởi chạy giao diện ứng dụng KnapSpot

**Trên Windows (PowerShell):**
```powershell
.\.venv\Scripts\python.exe main.py
```

**Trên macOS / Linux:**
```bash
python main.py
```

---

## 6. Hướng Dẫn Vận Hành Ứng Dụng & Kết Nối Spotify

Thanh điều hướng dọc bên trái cửa sổ cho phép chuyển đổi tức thời giữa hai phân hệ chính:

### 6.1. Phân hệ Đối sánh thuật toán (`BenchmarkTab`)
1. Chọn **Nguồn dữ liệu**: `Sinh mô phỏng` (6 họ tương quan chuẩn Pisinger gồm `Độc lập`, `Yếu`, `Mạnh`, `Subset-Sum`, `Nghịch đảo`, `W lớn`) hoặc `Kho nhạc` (500 bài hát mẫu).
2. Chọn **Số vật phẩm** ($N \in \{50, 200, 500, 1.000\}$), **Tỉ lệ sức chứa**, **Seed** tái lập kết quả, **Ngân sách Iso-NFE** (`Mặc định`, `10k NFE`, `25k NFE`) và **Số lượt chạy (Wilcoxon)** (`1`, `5`, `10`, `20`).
3. Bấm **Tham số** nếu muốn tinh chỉnh siêu tham số nội tại của từng thuật toán hoặc bật/tắt ước lượng nhiệt độ thích ứng `Adaptive T₀`.
4. Nhấn **Chạy thực nghiệm** (hoặc tổ hợp phím `Ctrl+R`, nhấn `Esc` để hủy tức thời). Trên khung đồ thị bên phải, có thể bấm chuyển giữa 4 chế độ trục hoành (`% tiến trình`, `Trục NFE`, `Trục ms`, `Vòng lặp`), bật nút **`X-Ray`** để soi độ phân tán Hamming giữa các nhánh chùm tia, và bấm **`Xuất CSV`** để lưu toàn bộ bảng thống kê.

### 6.2. Phân hệ Spotify Time-Boxer (`SpotifyTab`)
1. **Sử dụng ngay không cần tài khoản mạng**: Ứng dụng tự động nạp sẵn `Kho mẫu` 500 bài hát (`data/sample_500_tracks.csv`). Người dùng cũng có thể bấm **`Mở CSV`** để nạp bất kỳ tệp danh sách nhạc `.csv` nào xuất từ công cụ [Exportify](https://exportify.net/).
2. **Thiết lập gu nhạc & ràng buộc**: Kéo thanh trượt thời lượng mục tiêu (ví dụ `30p`, `45p`, `60p`, `90p`), chỉnh tỷ trọng `Độ nổi tiếng & Năm ra mắt`, nhập `Ca sĩ yêu thích` để cộng điểm ưu tiên, và chọn chế độ `Đa dạng ca sĩ (Phi tuyến)` (`Tuyến tính`, `Giảm biên` hoặc `Tối đa 2`).
3. **Chọn 1 trong 3 chế độ tối ưu ở góc trên bên phải**:
   - `Một danh sách`: Đối sánh cả 4 thuật toán kèm độ lệch `Lệch OPT / Lệch LP` ngay trên từng thẻ kết quả.
   - `Chọn gu nhạc`: Tự động giải 5 mức trọng số đánh đổi nhạc quen — nhạc lạ, vẽ đường biên `Pareto` tương tác và gắn nhãn vàng **`★ VIKOR`** cho phương án thỏa hiệp đa tiêu chí tối ưu.
   - `Chia nhiều phần`: Phân rã toàn bộ kho nhạc thành chuỗi các danh sách phát rời nhau hoàn toàn không trùng bài và cho phép xuất toàn bộ ra tệp `.csv`.

### 6.3. Kết nối trực tiếp Spotify Web API (Tùy chọn — OAuth 2.0 PKCE)
Nếu muốn dán trực tiếp liên kết URL playlist từ Spotify và lưu danh sách nhạc sau tối ưu ngược lên tài khoản Spotify cá nhân:
1. Truy cập [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), đăng nhập và bấm **Create App**.
2. Trong mục **Redirect URIs**, thêm chính xác địa chỉ: `http://127.0.0.1:8888/callback`, tích chọn **Web API** và lưu lại để lấy mã **`Client ID`** (cơ chế xác thực chuẩn **OAuth 2.0 PKCE** an toàn phía máy khách nên không cần `Client Secret`).
3. Trong giao diện `Spotify Time-Boxer` của KnapSpot, bấm nút **Kết nối Spotify** và dán `Client ID` trực tiếp vào hộp thoại thiết lập (hoặc tạo tệp `.env` từ mẫu `.env.example` ở thư mục gốc dự án).
