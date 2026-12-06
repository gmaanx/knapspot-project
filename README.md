# Đồ án KnapSpot — Giải bài toán cái túi 0/1 bằng Metaheuristics

Bộ khung mã nguồn Python cho đồ án môn Trí tuệ nhân tạo, giải quyết **Bài toán cái túi nhị phân (0/1 Knapsack Problem)** bằng bộ ba thuật toán Metaheuristics cài đặt thuần Python (**Simulated Annealing**, **Local Beam Search**, **Binary Firefly Algorithm**) và ứng dụng xếp danh sách nhạc theo khung thời lượng mục tiêu.

## 1. Cấu trúc thư mục

```text
knapspot-project/
├── core/
│   ├── __init__.py              # Xuất các lớp và hàm chuẩn cho toàn dự án
│   ├── knapsack.py              # [TV1 - Huỳnh Triết] Mô hình bài toán 0/1 Knapsack & sửa nghiệm
│   ├── simulated_annealing.py   # [TV2 - Thiên Đức] Thuật toán Tôi luyện mô phỏng (SA)
│   ├── local_beam.py            # [Nhóm trưởng] Thuật toán Tìm kiếm chùm cục bộ (Local Beam)
│   └── firefly.py               # [Nhóm trưởng] Thuật toán Đom đóm nhị phân (Binary Firefly)
├── data/
│   └── sample_500_tracks.csv    # Dữ liệu mẫu 500 bài nhạc phục vụ kiểm thử thực nghiệm
├── services/
│   ├── __init__.py
│   ├── csv_service.py           # Đọc/xuất dữ liệu CSV sang bài toán Knapsack
│   ├── benchmark.py             # Chạy thực nghiệm đối sánh nhiều thuật toán theo pipeline
│   └── spotify_service.py       # Tích hợp Spotify OAuth PKCE tải & tạo playlist
├── ui/                          # [Nhóm trưởng] Giao diện ứng dụng KnapSpot (PySide6)
│   ├── main_window.py           # Cửa sổ chính, thanh điều hướng & chuyển không gian
│   ├── theme.py                 # Hệ thống bảng màu Dark / Light & thiết kế Bento
│   ├── animations.py            # Hiệu ứng chuyển động mượt & Liquid Glass
│   ├── liquid.py                # Thành phần nút bấm, thẻ thuật toán & thanh chọn
│   ├── styles.qss               # Định kiểu giao diện Qt Stylesheet
│   ├── tabs/                    # Hai phân hệ: Đối sánh thuật toán & Spotify Time-Boxer
│   └── widgets/                 # Biểu đồ hội tụ, thẻ chỉ số & hộp thoại cài đặt
├── tests/
│   └── test_pipeline.py         # Bộ test tự động chấm riêng phần của TV1 và TV2
├── main.py                      # Điểm khởi chạy giao diện chính thức của ứng dụng KnapSpot
├── .env.example                 # Mẫu cấu hình Spotify Client ID & Redirect URI
├── requirements.txt             # Danh sách thư viện cần cài đặt
├── .gitignore                   # Danh sách thư mục và file Git tự động bỏ qua
└── README.md                    # Phân công chi tiết & hướng dẫn làm việc nhóm qua Git
```

## 2. Phân công nhiệm vụ và quy tắc ghép nối Pipeline

Mỗi thành viên phụ trách **đúng một file độc lập trong thư mục `core/`** theo chuẩn đầu vào và đầu ra đã định nghĩa sẵn. Tuyệt đối không tự ý đổi tên lớp, tên hàm hoặc kiểu dữ liệu trả về để tránh gãy luồng gọi hàm khi tổng hợp vào hệ thống chung.

| Thành viên | Họ và tên | Nhánh bắt buộc | File và hàm phụ trách | Giai đoạn |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** | **Huỳnh Triết** | `tv1` | File `core/knapsack.py` (5 phương thức của `KnapsackProblem`) | Giai đoạn 1 |
| **TV2** | **Thiên Đức** | `tv2` | File `core/simulated_annealing.py` (hàm `solve_simulated_annealing`) | Giai đoạn 2 *(làm song song được ngay)* |
| **TV3** | **Nhóm trưởng** | `main` | Bộ khung dự án, `core/local_beam.py`, `core/firefly.py`, `services/`, bộ test và tích hợp giao diện | Khởi tạo và tổng hợp |

### Chi tiết phần việc của TV1 — Huỳnh Triết (`nhánh tv1`)

* **File duy nhất cần sửa**: `core/knapsack.py` (tìm vùng đánh dấu `VÙNG CODE CỦA TV1 (HUỲNH TRIẾT)`).
* **5 phương thức cần hoàn thiện** bên trong lớp `KnapsackProblem` (mảng `solution: list[int]` gồm các phần tử `0` hoặc `1`, trong đó `1` là chọn vật phẩm):
  1. `evaluate(self, solution) -> tuple[float, int]`: Duyệt `solution`, cộng dồn và trả về `(total_value, total_weight)` của các vật phẩm có `bit == 1`.
  2. `is_feasible(self, solution) -> bool`: Trả về `True` nếu `total_weight <= self.capacity`, ngược lại trả về `False`.
  3. `fitness_with_penalty(self, solution, penalty_factor=None) -> float`: Nếu nghiệm hợp lệ thì trả về `total_value`; nếu vượt sức chứa thì phạt tuyến tính theo công thức `total_value - factor * (total_weight - self.capacity)`.
  4. `greedy_repair(self, solution, refill=False, rng=None, refill_jitter=0.0) -> tuple[list[int], float, int]`: Tạo bản sao `repaired = list(solution)`; nếu quá tải thì loại bỏ lần lượt vật phẩm có tỉ lệ `v/w` thấp nhất (`self.indices_by_ratio_asc`) cho tới khi `total_weight <= self.capacity`; nếu `refill=True` thì nhặt thêm vật phẩm `v/w` cao nhất (`self.indices_by_ratio_desc`) còn nhét vừa túi.
  5. `random_feasible_solution(self, rng, fill_ratio=None) -> tuple[list[int], float, int]`: Sinh ngẫu nhiên một nghiệm khởi đầu hợp lệ không vượt sức chứa.
* **Lệnh tự kiểm tra riêng cho Huỳnh Triết**:
  ```bash
  python -m unittest tests.test_pipeline.TestTV1HuynhTriet -v
  ```

### Chi tiết phần việc của TV2 — Thiên Đức (`nhánh tv2`)

* **File duy nhất cần sửa**: `core/simulated_annealing.py` (tìm vùng đánh dấu `VÙNG CODE CỦA TV2 (THIÊN ĐỨC)`).
* **Hàm cần hoàn thiện**: `solve_simulated_annealing(problem, config, progress_callback, cancel_event) -> OptimizationResult`.
* **Yêu cầu cài đặt thuật toán Tôi luyện mô phỏng (Simulated Annealing)**:
  1. Khởi tạo `rng = random.Random(cfg.seed)` và lấy nghiệm ban đầu hợp lệ từ `problem.random_feasible_solution(rng)`.
  2. Chạy vòng lặp từ `1` đến `cfg.max_iterations` (nhớ kiểm tra `if cancel_event is not None and cancel_event.is_set(): break`).
  3. Tại mỗi bước, sinh nghiệm láng giềng bằng thao tác đảo bit `0 <-> 1` (hoặc hoán đổi 1 vật phẩm trong túi với 1 vật phẩm ngoài túi khi túi đầy), tính độ lệch hàm thích nghi `delta = candidate_fitness - current_fitness`.
  4. Áp dụng **tiêu chuẩn Metropolis**:
     * Nếu `delta >= 0`: chấp nhận ngay nghiệm mới.
     * Nếu `delta < 0`: chấp nhận nghiệm mới với xác suất `math.exp(max(-700.0, delta / temperature))`.
  5. Cập nhật kỷ lục `best_solution`, `best_value`, `best_weight` khi nghiệm hợp lệ (`weight <= problem.capacity`) và tốt hơn kỷ lục cũ; giảm nhiệt độ `temperature = max(cfg.min_temp, temperature * cfg.cooling_rate)`; lưu `best_value` vào `convergence_history` sau mỗi vòng lặp.
  6. Trả về đối tượng `OptimizationResult(algorithm="Simulated Annealing", ...)` đảm bảo `total_weight <= problem.capacity`.
* **Lệnh tự kiểm tra riêng cho Thiên Đức** *(chạy độc lập được ngay kể cả khi TV1 chưa gộp code)*:
  ```bash
  python -m unittest tests.test_pipeline.TestTV2ThienDuc -v
  ```

### Lưu ý quan trọng khi sửa code

1. Mỗi người **chỉ sửa đúng 1 file** được giao cho mình (`core/knapsack.py` với Huỳnh Triết, `core/simulated_annealing.py` với Thiên Đức), không sửa sang file của thành viên khác.
2. Sau khi viết xong, chạy đồng thời cả hai lệnh dưới đây để chắc chắn chương trình chạy mượt từ đầu đến cuối không báo lỗi:
   ```bash
   python main.py
   python -m unittest discover -s tests -v
   ```

## 3. Lần đầu tham gia: Clone dự án và cài môi trường

Lệnh `git clone` **chỉ thực hiện đúng một lần duy nhất** lúc mới tải dự án về máy. Những ngày làm việc tiếp theo, bạn **không cần xóa thư mục đi để clone lại**.

### Bước 1: Chấp nhận lời mời cộng tác trên GitHub

Mở email hoặc truy cập https://github.com/gmaanx/knapspot-project/invitations và bấm **Accept invitation** để tài khoản GitHub của bạn có quyền đẩy nhánh lên kho mã nguồn chung.

### Bước 2: Tải dự án về máy tính

Mở Terminal hoặc PowerShell tại thư mục muốn lưu bài rồi chạy:

```bash
git clone https://github.com/gmaanx/knapspot-project.git
cd knapspot-project
```

Mặc định sau khi `git clone`, máy bạn sẽ đứng ở nhánh gốc `main`. Nếu muốn tải thêm nhánh của thành viên khác trên GitHub về xem thử, dùng lệnh:

```bash
git fetch origin
git switch ten_nhanh
```

### Bước 3: Tạo môi trường ảo và cài thư viện

File `.gitignore` đã tự động bỏ qua cả `.venv` lẫn `venv`, nên thư mục môi trường ảo sẽ không bị đẩy nhầm lên GitHub. Ưu tiên dùng Python 3.10 trở lên (khuyến nghị Python 3.12).

Trên Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu PowerShell chặn quyền chạy script kích hoạt, gọi thẳng Python trong `.venv` mà không cần kích hoạt:

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Trên Windows CMD:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

Trên macOS hoặc Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Sau khi cài xong thư viện, chạy thử chương trình khung ngay bằng lệnh:

```bash
python main.py
```

## 4. Khi bắt đầu nhiệm vụ hoặc cập nhật code mới: Có cần clone lại không?

Câu trả lời là **KHÔNG cần clone lại**. Bạn chỉ cần mở lại thư mục `knapspot-project` đã có sẵn trên máy và làm theo một trong hai trường hợp dưới đây:

### Trường hợp 1: Bạn bắt đầu làm lần đầu và chưa tạo nhánh cá nhân

Chuyển về nhánh `main`, kéo code mới nhất từ GitHub về máy, sau đó tách nhánh riêng cho mình:

```text
                                       o===o===o  nhánh tv1 hoặc tv2 dùng git switch -c
                                      /
o=========o=========o================o===> nhánh main sau khi git pull origin main
```

Lệnh thực hiện cho **TV1 (Huỳnh Triết)**:

```bash
git switch main
git pull origin main
git switch -c tv1
```

Lệnh thực hiện cho **TV2 (Thiên Đức)**:

```bash
git switch main
git pull origin main
git switch -c tv2
```

### Trường hợp 2: Bạn đã tạo nhánh cá nhân từ trước và muốn kéo code mới từ `main`

Nếu bạn đã tạo nhánh `tv2` từ hôm trước, và nay Huỳnh Triết vừa gộp xong `tv1` vào `main`, bạn cập nhật code mới nhất từ `main` sang nhánh của mình như sau:

```text
o=========o====================o===> nhánh main dùng git pull origin main
           \                    \
            o======o=============o===o===> nhánh tv2 dùng git merge main rồi code tiếp
             code đang làm của TV2
```

Lệnh thực hiện:

```bash
git switch main
git pull origin main
git switch tv2
git merge main
```

## 5. Hướng dẫn trực quan cách phân nhánh và chuyển nhánh

Tuyệt đối không viết code trực tiếp khi đang đứng ở nhánh `main`. Sơ đồ phân nhánh và gộp nhánh của nhóm như sau:

```text
              Huỳnh Triết code core/knapsack.py
              o=======o=======o  nhánh tv1
             /                 \
o===========o===================o=============o===> nhánh main chuẩn
             \                               /
              o=========o=========o=========o  nhánh tv2 gộp vào main
               Thiên Đức code core/simulated_annealing.py
```

### Tạo nhánh mới bằng cờ `-c` hoặc `-b`

Sau khi đang đứng ở bản `main` mới nhất, dùng một trong hai lệnh tương đương để vừa tạo nhánh mới vừa chuyển sang nhánh đó (ví dụ cho Huỳnh Triết là `tv1`, Thiên Đức đổi thành `tv2`):

```bash
# Cách 1 dùng git switch kèm cờ -c (create)
git switch -c tv1

# Cách 2 dùng git checkout kèm cờ -b (branch)
git checkout -b tv1
```

### Kiểm tra nhánh hiện tại trước khi gõ code

Luôn chạy lệnh dưới đây trước khi sửa file:

```bash
git branch
```

Màn hình sẽ hiện danh sách nhánh trên máy bạn:

```text
  main
* tv1
```

Phải chắc chắn dấu sao `*` đang nằm trước nhánh cá nhân của bạn (`* tv1` hoặc `* tv2`) chứ không nằm trước `main`.

### Chuyển qua lại giữa các nhánh đã tạo sẵn

Cờ `-c` và `-b` chỉ dùng một lần duy nhất lúc khởi tạo nhánh mới. Những lần sau, khi nhánh đã có sẵn trên máy, chỉ gõ tên nhánh:

```bash
git switch tv1
# Hoặc đối với Thiên Đức:
git switch tv2
```

Lưu ý trước khi chuyển sang nhánh khác, nhớ lưu file và `git commit` những gì đang sửa dở ở nhánh hiện tại.

## 6. Lưu code, đẩy nhánh lên GitHub và gửi yêu cầu gộp code (Pull Request)

Sau khi viết xong code trên nhánh cá nhân và kiểm tra xanh toàn bộ bài test, thực hiện lần lượt 4 bước sau để gửi yêu cầu gộp code vào `main`:

### Bước 1: Kiểm tra lại file đã sửa

```bash
git status
git diff
```

Đảm bảo chỉ có đúng file nhiệm vụ của bạn thay đổi (`core/knapsack.py` đối với Huỳnh Triết, hoặc `core/simulated_annealing.py` đối với Thiên Đức).

### Bước 2: Đóng gói thay đổi bằng `git add` và `git commit`

Chỉ `git add` đúng tên file bạn phụ trách để không đẩy nhầm file nháp:

* **Đối với TV1 (Huỳnh Triết)**:
  ```bash
  git add core/knapsack.py
  git commit -m "TV1 Huynh Triet hoan thanh mo hinh 0/1 Knapsack"
  ```

* **Đối với TV2 (Thiên Đức)**:
  ```bash
  git add core/simulated_annealing.py
  git commit -m "TV2 Thien Duc hoan thanh thuat toan Simulated Annealing"
  ```

### Bước 3: Đồng bộ với `main` lần cuối và đẩy nhánh lên GitHub

```bash
git fetch origin
git merge origin/main
git push -u origin tv1
```

*(Thiên Đức thay `tv1` bằng `tv2`: `git push -u origin tv2`. Từ lần đẩy thứ hai trở đi trên cùng nhánh đó, chỉ cần gõ ngắn gọn `git push`).*

### Bước 4: Tạo yêu cầu gộp code Pull Request trên GitHub

1. Mở trình duyệt truy cập https://github.com/gmaanx/knapspot-project.
2. **Cách nhanh ngay sau khi vừa push**: Ở đầu trang sẽ xuất hiện khung màu vàng hiện tên nhánh vừa đẩy lên (`tv1` hoặc `tv2`), bấm ngay nút màu xanh **Compare & pull request**.
3. **Cách làm nếu không thấy khung màu vàng**:
   * Mở thẻ **Pull requests** hoặc truy cập thẳng https://github.com/gmaanx/knapspot-project/pulls.
   * Bấm nút màu xanh **New pull request** ở góc phải.
   * Giữ nguyên ô bên trái **base: `main`**, chọn ô bên phải **compare: `tv1`** (hoặc **`tv2`**).
   * Kiểm tra lại nội dung thay đổi bên dưới rồi bấm **Create pull request**.
4. Điền tiêu đề rõ ràng (ví dụ: `TV1 - Huỳnh Triết hoàn thành core/knapsack.py`), đính kèm kết quả chạy `unittest` vào ô mô tả nếu cần, bấm **Create pull request** rồi báo lên nhóm chat để nhóm trưởng duyệt.

> **Mẹo quan trọng**: Nếu sau khi gửi Pull Request cần chỉnh sửa thêm vài dòng code, bạn **không cần đóng hay tạo lại Pull Request mới**. Chỉ cần sửa code trên nhánh cá nhân ở máy, chạy lại `git add`, `git commit` và `git push` là Pull Request trên GitHub tự động cập nhật.

## 7. Hướng dẫn duyệt và gộp code (Merge) vào nhánh `main`

Vì TV1 chỉ sửa `core/knapsack.py` và TV2 chỉ sửa `core/simulated_annealing.py`, hai nhánh hoàn toàn tách biệt nên Git sẽ tự động gộp mượt mà không xung đột.

### Cách 1: Duyệt và gộp trực tiếp trên web GitHub

1. Mở https://github.com/gmaanx/knapspot-project/pulls và bấm vào Pull Request của thành viên.
2. Sang thẻ **Files changed** kiểm tra chắc chắn thành viên chỉ sửa đúng file được giao và không đổi chữ ký hàm.
3. Quay lại thẻ **Conversation**:
   * Khi hiện thông báo xanh **This branch has no conflicts with the base branch**, bấm **Merge pull request** -> **Confirm merge**.

### Cách 2: Kéo về máy kiểm thử bằng `unittest` trước khi gộp

Nhóm trưởng có thể kéo nhánh của thành viên về máy chạy bộ test tự chấm trước khi đẩy lên `main`:

```bash
git fetch origin
git switch main
git pull origin main
git merge origin/tv1
python -m unittest discover -s tests -v
python main.py
git push origin main
```

*(Tương tự thay `origin/tv1` bằng `origin/tv2` khi duyệt bài của Thiên Đức).*

## 8. Một số lệnh cứu nguy thường gặp

1. Lỡ tay sửa nhầm sang file của người khác khi chưa commit và muốn khôi phục file đó về nguyên trạng ban đầu:
   ```bash
   git restore ten_file.py
   ```
2. Kiểm tra lịch sử 5 lần commit gần nhất trên nhánh hiện tại:
   ```bash
   git log --oneline -n 5
   ```
3. Kiểm tra nhanh mình đang đứng ở nhánh nào và những file nào đang bị thay đổi:
   ```bash
   git status
   ```
