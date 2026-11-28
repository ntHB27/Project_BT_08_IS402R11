# Đo đạc hiệu năng đọc ghi, truyền tải và tính toán

> Phục vụ rubric **1.3** (so sánh tốc độ máy chủ truyền thống và cloud), **3.1** (tốc độ đọc ghi), **3.4** (giải pháp tối ưu lưu trữ và tốc độ đọc ghi).
> Toàn bộ số liệu trong mục này sinh ra từ script [`orchestrator/io_benchmark.py`](../orchestrator/io_benchmark.py) và có thể chạy lại bằng các lệnh ở mục 4. Kết quả thô: [`io_benchmark_laptop.json`](../io_benchmark_laptop.json), [`io_benchmark_azure-vm.json`](../io_benchmark_azure-vm.json).

---

## 1. Mục tiêu

| Câu hỏi | Rubric | Nhóm phép đo |
|---|---|---|
| Lưu dữ liệu đánh giá của mỗi rạp bằng định dạng nào thì gọn và đọc nhanh nhất? | 3.1, 3.4 | [1] Định dạng lưu trữ |
| Nạp dữ liệu từ SQLite vào bộ nhớ để train mất bao lâu, tốn bao nhiêu RAM? | 3.1, 3.4 | [2] Truy cập dữ liệu |
| Gói ma trận V mỗi rạp gửi lên cloud nặng bao nhiêu, có cách nào nhẹ hơn? | 3.4 | [3] Gói dữ liệu gửi lên |
| Gọi server trên cloud nhanh hay chậm, nén gzip có giúp ích không? | 3.1 | [4] Mạng |
| Cùng một công việc, laptop hay Azure VM chạy nhanh hơn? | 1.3 | [5] Tính toán |

---

## 2. Môi trường đo

| | Máy chủ truyền thống (laptop) | Cloud (Azure VM) |
|---|---|---|
| Thiết bị | MacBook Pro, chip **Apple M2** | Azure VM **Standard B2s v2**, region **East Asia** |
| Hệ điều hành | macOS (Darwin 24.6.0), arm64 | Ubuntu (Linux 7.0.0-1020-azure), x86_64 |
| CPU | 8 nhân | 2 vCPU |
| RAM | 8 GB | 8 GiB |
| Python / NumPy | 3.14.0 / 2.5.3 | 3.12.3 / 2.5.3 |
| Kết nối tới server | Internet từ Việt Nam tới Azure East Asia | `localhost` (server chạy trên chính VM) |

**Dữ liệu:** MovieLens 100K đã chia cho 4 rạp (`data/client_1..4.db`: 36.000 / 24.000 / 14.400 / 5.600 đánh giá), ma trận V kích thước 1682 phim × 32 chiều.

**Kích thước dữ liệu (rubric 1.3):** thuộc nhóm **MB**.

| Thành phần | Dung lượng |
|---|---:|
| 4 database của 4 rạp (`client_1..4.db`) | 2.4 + 1.6 + 1.0 + 0.4 ≈ 5.4 MB |
| Tập kiểm thử (`test.db`) | 1.3 MB |
| Danh mục phim (`item_mapping.json`) | 0.3 MB |
| Một gói V gửi lên mỗi round (JSON) | 1.2 MB |

---

## 3. Pipeline đo

```
                 ┌──────────────────────────── orchestrator/io_benchmark.py ───────────────────────────┐
data/client_k.db │ [1] bench_storage   ghi/đọc cùng 36.000 dòng ra SQLite, CSV, JSON, NPZ, CSR          │
(SQLite, 4 rạp)  │ [2] bench_access    SQLite → mảng train, SQLite → CSR; đo RAM của CSR và ma trận đầy đủ │
        │        │ [3] bench_payload   train 1 round → đóng gói V theo 6 định dạng → đo kích thước, thời gian │──→ io_benchmark_<máy>.json
        └───────►│ [4] bench_network   GET /health ×28, GET V có/không gzip ×7 tới server (chỉ GET)       │
                 │ [5] bench_compute   train 1 round mỗi rạp; chạy Fed-LCCF đủ 20 round                    │
                 └──────────────────────────────────────────────────────────────────────────────────────┘
   Chạy trên laptop  ──→ io_benchmark_laptop.json   ┐
   Chạy trên Azure VM ──→ io_benchmark_azure-vm.json ┴─→ --compare ──→ io_benchmark_compare.md (bảng)
                                                                    └→ io_benchmark_compare.png (biểu đồ)
```

### 3.1. Nguyên tắc bấm giờ

Mọi phép đo dùng chung hàm `timed()`: chạy một việc **7 lần**, bấm giờ bằng `time.perf_counter()` (đồng hồ độ phân giải cao, không bị ảnh hưởng khi đổi giờ hệ thống), rồi lấy **trung vị**. Trung vị loại được lần chạy đầu chậm do chưa có cache và các lần máy bận việc khác.

```python
# orchestrator/io_benchmark.py, dòng 51
def timed(fn, repeats):
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)   # mili giây
    return {"ms_median": round(statistics.median(times), 3), "ms_min": round(min(times), 3), "_result": result}
```

### 3.2. Từng nhóm phép đo

**[1] Định dạng lưu trữ** (`bench_storage`, dòng 72). Đọc 36.000 đánh giá của Rạp 1 rồi ghi ra thư mục tạm theo 5 định dạng. Với mỗi định dạng đo **dung lượng file** (`stat().st_size`), **thời gian ghi** và **thời gian đọc lại toàn bộ**.

```python
for name, ext, w, r in [
    ("SQLite (+index)", ".db", sqlite_write, sqlite_read),      # bảng ratings + index theo user_id
    ("CSV", ".csv", csv_write, csv_read),
    ("JSON", ".json", json_write, json_read),
    ("NPZ (columns, compressed)", ".npz", npz_write, npz_read), # 4 cột NumPy, nén
    ("CSR sparse (.npz)", ".csr.npz", csr_write, csr_read),     # ma trận thưa user × item
]:
    wt = timed(lambda: w(p), repeats // 2)
    rt = timed(lambda: r(p), repeats)
    out.append({"format": name, "bytes": p.stat().st_size, "write_ms": wt["ms_median"], "read_ms": rt["ms_median"]})
```

**[2] Truy cập dữ liệu** (`bench_access`, dòng 137). Dùng đúng lớp `ClientDataLoader` mà client dùng khi train. Đo thời gian `get_train_samples()` (SQLite → 3 mảng user, item, rating) và `load_sparse_matrix()` (SQLite → CSR). Bộ nhớ CSR tính bằng tổng `nbytes` của 3 mảng `data`, `indices`, `indptr`. Ma trận đầy đủ tính bằng 943 × 1682 × 4 byte.

**[3] Gói dữ liệu gửi lên** (`bench_payload`, dòng 157). Train 1 round trên dữ liệu thật để có V thật, rồi đóng gói theo 6 kiểu: JSON đầy đủ (cách hệ thống đang dùng), JSON + gzip, JSON thưa (chỉ phim có người xem), JSON thưa + gzip, nhị phân float32, nhị phân float16. Đo **số byte** và thời gian **đóng gói / mở gói**. Làm cho Rạp 1 (nhiều dữ liệu) và Rạp 4 (ít dữ liệu).

**[4] Mạng** (`http_get` dòng 193, `bench_network` dòng 205). Gửi request HTTP thật tới server. Header `Accept-Encoding` dùng để bật hoặc tắt gzip. Đo thời gian từ lúc gửi tới lúc nhận đủ dữ liệu, và số byte thực sự truyền trên đường mạng.

```python
def http_get(url, gzip_ok):
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip" if gzip_ok else "identity"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()                                  # byte thực sự đi qua mạng
        enc = resp.headers.get("Content-Encoding", "")
    t_net = (time.perf_counter() - t0) * 1000.0
    ...
```

- `/health` gọi 28 lần, báo cáo trung vị, p95 và nhỏ nhất.
- Tải V (`/api/v1/fl/get_global_factors/0`) 7 lần không nén và 7 lần có gzip.
- **Chỉ dùng GET**, không gửi dữ liệu lên, nên không làm thay đổi trạng thái train của server.

**[5] Tính toán** (`bench_compute`, dòng 233). Train 1 round (5 epoch SGD) cho từng rạp, và chạy trọn Fed-LCCF 20 round trong cùng một tiến trình (dùng `BenchmarkRunner` của `orchestrator/benchmark.py`), báo cáo tổng thời gian và RMSE để chắc chắn hai máy chạy ra cùng một kết quả (RMSE 0.9266 trên cả hai máy).

---

## 4. Cách chạy lại

```bash
# Trên laptop (đo mạng qua Internet tới server Azure)
python -m orchestrator.io_benchmark --label laptop --server-url http://20.205.138.153:8000

# Trên Azure VM (đo mạng tới server chạy trên chính VM)
python -m orchestrator.io_benchmark --label azure-vm --server-url http://localhost:8000

# Gộp kết quả: in bảng, ghi io_benchmark_compare.md và io_benchmark_compare.png
python -m orchestrator.io_benchmark --compare io_benchmark_laptop.json io_benchmark_azure-vm.json
```

Kết quả thô của mỗi máy nằm trong `io_benchmark_laptop.json` và `io_benchmark_azure-vm.json` (kèm thông tin máy và thời điểm đo).

---

## 5. Kết quả

### 5.1. Định dạng lưu trữ (Rạp 1, 36.000 đánh giá) — rubric 3.1, 3.4

| Định dạng | Dung lượng | Ghi (laptop / VM) | Đọc (laptop / VM) |
|---|---:|---:|---:|
| **SQLite + index** (hệ thống đang dùng) | 1044 KB | 45.6 / 97.6 ms | 16.6 / 22.5 ms |
| CSV | 766 KB | 30.9 / 59.8 ms | 4.5 / 6.3 ms |
| JSON | 2559 KB | 45.3 / 71.7 ms | 35.6 / 26.2 ms |
| NPZ nén theo cột | 124 KB | 27.3 / 30.8 ms | 0.2 / 0.5 ms |
| **CSR thưa (.npz)** | **62 KB** | 15.3 / 17.9 ms | 0.6 / 1.4 ms |

### 5.2. Bộ nhớ khi nạp dữ liệu để train — rubric 3.4

| Rạp | Số đánh giá | Mật độ | Ma trận đầy đủ | CSR | Tiết kiệm |
|---|---:|---:|---:|---:|---:|
| 1 | 36.000 | 2.27% | 6196 KB | 285 KB | 95.4% |
| 2 | 24.000 | 1.51% | 6196 KB | 191 KB | 96.9% |
| 3 | 14.400 | 0.91% | 6196 KB | 116 KB | 98.1% |
| 4 | 5.600 | 0.35% | 6196 KB | 47 KB | 99.2% |

### 5.3. Gói V gửi lên cloud (1682 × 32) — rubric 3.4

| Định dạng | Rạp 1 | Rạp 4 | Đóng gói Rạp 1 (laptop / VM) |
|---|---:|---:|---:|
| **JSON đầy đủ** (đang dùng) | 1197 KB | 1198 KB | 20.1 / 25.3 ms |
| JSON + gzip | 494 KB | 493 KB | 125.2 / 188.0 ms |
| JSON thưa | 1127 KB | 582 KB | 18.4 / 23.8 ms |
| JSON thưa + gzip | 466 KB | 240 KB | 117.4 / 177.3 ms |
| Nhị phân float32 | 210 KB | 210 KB | 0.01 / 0.02 ms |
| **Nhị phân float16** | **105 KB** | **105 KB** | 0.02 / 0.19 ms |

### 5.4. Laptop so với Azure VM — rubric 1.3

| Nhóm | Phép đo | Laptop | Azure VM |
|---|---|---:|---:|
| Đọc ghi | Đọc SQLite (Rạp 1) | 16.6 ms | 22.5 ms |
| Đọc ghi | Ghi SQLite (Rạp 1) | 45.6 ms | 97.6 ms |
| Đọc ghi | SQLite → CSR (Rạp 1) | 27.9 ms | 30.1 ms |
| Tính toán | Train 1 round Rạp 1 (5 epoch) | 148.7 ms | 297.9 ms |
| Tính toán | Fed-LCCF 20 round | 2.43 s | 4.37 s |
| Tính toán | Nén V bằng gzip | 125.2 ms | 188.0 ms |
| Mạng | Độ trễ `/health` (trung vị) | 106.9 ms | 0.6 ms |
| Mạng | Tải V không nén (1077 KB) | 445.3 ms | 5.9 ms |
| Mạng | Tải V có gzip (482 KB) | 565.7 ms | 165.5 ms |

![So sánh laptop và Azure VM](../io_benchmark_compare.png)

---

## 6. Phân tích

1. **Tính toán: laptop nhanh hơn VM khoảng 2 lần.** Laptop có 8 nhân đời mới, VM B2s v2 chỉ có 2 vCPU. Cloud không tự động nhanh hơn máy cá nhân về tính toán thuần. Lợi thế của cloud nằm ở chỗ khác: server chạy liên tục, có địa chỉ công khai để 4 rạp ở xa cùng kết nối, và có thể đổi sang gói VM mạnh hơn mà không phải mua phần cứng.
2. **Mạng mới là nút thắt.** Một round train ở rạp chỉ mất 0.15–0.3 s, trong khi gửi và nhận V qua Internet mất khoảng 0.5 s. Thời gian truyền lớn hơn thời gian tính, nên tối ưu đường truyền mang lại nhiều hơn tối ưu tính toán.
3. **Gzip phản tác dụng trên VM nhỏ.** Gzip giảm 55% dung lượng V, nhưng nén ở mức cao tốn CPU: tải V trong VM tăng từ 5.9 ms lên 165 ms, qua Internet tăng từ 445 ms lên 566 ms.
4. **SQLite chưa phải định dạng nhanh nhất** về đọc (16.6 ms so với 0.6 ms của CSR), nhưng chỉ phải đọc một lần lúc khởi động và có ưu điểm truy vấn, cập nhật từng dòng, phù hợp với dữ liệu rạp phát sinh liên tục.

## 7. Giải pháp tối ưu — rubric 3.4

| Giải pháp | Hiện trạng | Hiệu quả đo được |
|---|---|---|
| Lưu mỗi rạp một file SQLite, có index theo `user_id` | ✅ Đã áp dụng | Đọc một lần khoảng 17–23 ms, cập nhật từng dòng được |
| Nạp dữ liệu vào **ma trận thưa CSR** để train | ✅ Đã áp dụng | Giảm **95–99%** RAM so với ma trận đầy đủ |
| Gửi V dạng **thưa** (chỉ phim có người xem) | ✅ Có tùy chọn `--sparse-upload` | Rạp 4 giảm từ 1198 KB xuống 582 KB (không dùng chung được với DP) |
| **Tắt gzip hoặc giảm mức nén** trên server | 🔧 Đề xuất | Tải V trong cloud 165 ms → 6 ms |
| Gửi V dạng **nhị phân float16** thay vì JSON | 🔧 Đề xuất | 1197 KB → 105 KB (nhỏ hơn 11 lần), đóng gói gần như tức thời |
| Đặt server ở **region gần các rạp** | 🔧 Đề xuất, đo ở mục 3.3 | Độ trễ là thành phần lớn nhất của mỗi round |

## 8. Hạn chế của phép đo

- Dữ liệu nhỏ (khoảng 5 MB) nên các phép đo đọc ghi ở mức mili giây, dễ bị ảnh hưởng bởi việc máy đang bận. Đã giảm ảnh hưởng bằng cách chạy 7 lần và lấy trung vị.
- Phép đo mạng trên VM dùng `localhost`, chỉ thể hiện chi phí xử lý của server, không có độ trễ mạng. Độ trễ giữa các region được đo riêng ở mục 3.3.
- Laptop và VM khác kiến trúc CPU (arm64 và x86_64) và phiên bản Python (3.14 và 3.12), nên so sánh phản ánh **cấu hình cụ thể** chứ không phải mọi laptop và mọi VM.
