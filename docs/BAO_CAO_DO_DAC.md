# Đo đạc hiệu năng đọc ghi, truyền tải và tính toán

> Phục vụ rubric **1.3** (so sánh tốc độ máy chủ truyền thống và cloud), **3.1** (tốc độ đọc ghi), **3.2** (ETL tự động, mục 10), **3.3** (độ trễ khi đặt server ở region khác, mục 9), **3.4** (giải pháp tối ưu lưu trữ và tốc độ đọc ghi).
> Toàn bộ số liệu trong mục này sinh ra từ script [`orchestrator/io_benchmark.py`](../orchestrator/io_benchmark.py) và có thể chạy lại bằng các lệnh ở mục 4. Kết quả thô: [`io_benchmark_laptop.json`](../io_benchmark_laptop.json), [`io_benchmark_azure-vm.json`](../io_benchmark_azure-vm.json).

---

## 1. Mục tiêu

| Câu hỏi | Rubric | Nhóm phép đo |
|---|---|---|
| Lưu dữ liệu đánh giá của mỗi rạp bằng định dạng nào thì gọn và đọc nhanh nhất? | 3.1, 3.4 | [1] Định dạng lưu trữ |
| Đọc ghi trên dịch vụ lưu trữ cloud (Azure Blob Storage) nhanh cỡ nào, gọi từ xa và gọi cùng region khác nhau bao nhiêu? | 3.1 | [1b] Blob Storage |
| Nạp dữ liệu từ SQLite vào bộ nhớ để train mất bao lâu, tốn bao nhiêu RAM? | 3.1, 3.4 | [2] Truy cập dữ liệu |
| Gói ma trận V mỗi rạp gửi lên cloud nặng bao nhiêu, có cách nào nhẹ hơn? | 3.4 | [3] Gói dữ liệu gửi lên |
| Gọi server trên cloud nhanh hay chậm, nén gzip có giúp ích không? | 3.1 | [4] Mạng |
| Cùng một công việc, laptop hay Azure VM chạy nhanh hơn? | 1.3 | [5] Tính toán |
| Đặt server ở region xa hơn thì hệ thống chậm đi bao nhiêu? | 3.3 | Mục 9 (script riêng) |
| Thu thập và tiền xử lý dữ liệu có chạy tự động trên cloud được không? | 3.2 | Mục 10 (Azure Function) |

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
| Kết nối tới Blob Storage | Internet từ Việt Nam tới East Asia | Mạng nội bộ Azure (cùng region East Asia) |
| Thời điểm đo | 29/11/2026, 11:00 (giờ Việt Nam) | 29/11/2026, 11:12 (giờ Việt Nam) |

**Lưu trữ cloud:** Storage Account `fedlccfetl1502` (Azure Blob Storage, region East Asia, Standard LRS), là Storage Account của luồng ETL ở mục 10. Phép đo dùng một container riêng `iobench` (Private) và xóa file đo ngay sau khi đo xong.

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
(SQLite, 4 rạp)  │ [1b] bench_blob     upload/download đúng 5 file đó lên Azure Blob Storage (container iobench) │
                 │ [2] bench_access    SQLite → mảng train, SQLite → CSR; đo RAM của CSR và ma trận đầy đủ │
        │        │ [3] bench_payload   train 1 round → đóng gói V theo 6 định dạng → đo kích thước, thời gian │──→ io_benchmark_<máy>.json
        └───────►│ [4] bench_network   GET /health ×28, GET V có/không gzip ×7 tới server (chỉ GET)       │
                 │ [5] bench_compute   train 1 round mỗi rạp; chạy Fed-LCCF đủ 20 round                    │
                 └──────────────────────────────────────────────────────────────────────────────────────┘
   Chạy trên laptop  ──→ io_benchmark_laptop.json   ┐
   Chạy trên Azure VM ──→ io_benchmark_azure-vm.json ┴─→ --compare ──→ io_benchmark_compare.md (bảng)
                                                                    └→ io_benchmark_compare.png (biểu đồ)
```

### 3.1. Nguyên tắc bấm giờ

Mọi phép đo dùng chung hàm `timed()`: chạy một việc nhiều lần (mặc định `--repeats 7`; riêng các phép **ghi** ở [1] và [1b] chạy `repeats // 2` = **3 lần**), bấm giờ bằng `time.perf_counter()` (đồng hồ độ phân giải cao, không bị ảnh hưởng khi đổi giờ hệ thống), rồi lấy **trung vị**. Trung vị loại được lần chạy đầu chậm do chưa có cache và các lần máy bận việc khác.

```python
# orchestrator/io_benchmark.py, dòng 55
def timed(fn, repeats):
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000.0)   # mili giây
    return {"ms_median": round(statistics.median(times), 3), "ms_min": round(min(times), 3), "_result": result}
```

### 3.2. Từng nhóm phép đo

**[1] Định dạng lưu trữ** (`bench_storage`, dòng 79). Đọc 36.000 đánh giá của Rạp 1 rồi ghi ra thư mục tạm theo 5 định dạng. Với mỗi định dạng đo **dung lượng file** (`stat().st_size`), **thời gian ghi** và **thời gian đọc lại toàn bộ**.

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

**[1b] Blob Storage** (`bench_blob`, dòng 157). Lấy đúng 5 file vừa tạo ở [1], **upload** từng file lên container `iobench` của Storage Account ETL rồi **download** lại, so sánh số byte để chắc chắn tải về đầy đủ, sau đó xóa file trên Blob. Đo thêm **ping** (một request đọc thông tin container, không có dữ liệu) để tách độ trễ mạng ra khỏi thời gian truyền. Phần này chỉ chạy khi có biến môi trường `ETL_STORAGE_CONNECTION` (connection string của Storage Account), nên chạy không có Azure vẫn được.

```python
conn = os.environ.get("ETL_STORAGE_CONNECTION")
container = BlobServiceClient.from_connection_string(conn).get_container_client("iobench")
for s in storage_rows:                                   # 5 file của bước [1]
    data = s["_path"].read_bytes()
    blob = container.get_blob_client(f"{platform.node()}-{s['_path'].name}")
    up   = timed(lambda: blob.upload_blob(data, overwrite=True), repeats // 2)   # ghi lên Blob
    down = timed(lambda: blob.download_blob().readall(), repeats)                # đọc từ Blob
    blob.delete_blob()
```

Khác với [1]: thời gian ở [1] gồm cả **chuyển dữ liệu sang định dạng** (ví dụ tạo bảng và index SQLite) rồi ghi ổ đĩa, còn [1b] chỉ là **truyền một file đã có sẵn** qua mạng tới Blob. Vì vậy [1b] đo đúng chi phí của nơi lưu trữ, không lẫn chi phí xử lý.

**[2] Truy cập dữ liệu** (`bench_access`, dòng 195). Dùng đúng lớp `ClientDataLoader` mà client dùng khi train. Đo thời gian `get_train_samples()` (SQLite → 3 mảng user, item, rating) và `load_sparse_matrix()` (SQLite → CSR). Bộ nhớ CSR tính bằng tổng `nbytes` của 3 mảng `data`, `indices`, `indptr`. Ma trận đầy đủ tính bằng 943 × 1682 × 4 byte.

Khi train, client đi đúng đường `get_train_samples()`: `client_agent` đọc SQLite ra 3 mảng `users` (int32), `items` (int32), `ratings` (float32) rồi đưa vào `MatrixFactorization.fit()` (mini-batch SGD). **CSR không được dùng khi train**, chỉ được đo để so sánh với một định dạng thưa phổ biến khác. Bộ nhớ của 3 mảng train bằng số đánh giá × 12 byte (4 + 4 + 4).

**[3] Gói dữ liệu gửi lên** (`bench_payload`, dòng 215). Train 1 round trên dữ liệu thật để có V thật, rồi đóng gói theo 6 kiểu: JSON đầy đủ (cách hệ thống đang dùng), JSON + gzip, JSON thưa (chỉ phim có người xem), JSON thưa + gzip, nhị phân float32, nhị phân float16. Đo **số byte** và thời gian **đóng gói / mở gói**. Làm cho Rạp 1 (nhiều dữ liệu) và Rạp 4 (ít dữ liệu).

**[4] Mạng** (`http_get` dòng 251, `bench_network` dòng 263). Gửi request HTTP thật tới server. Header `Accept-Encoding` dùng để bật hoặc tắt gzip. Đo thời gian từ lúc gửi tới lúc nhận đủ dữ liệu, và số byte thực sự truyền trên đường mạng.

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

**[5] Tính toán** (`bench_compute`, dòng 291). Train 1 round (5 epoch SGD) cho từng rạp, và chạy trọn Fed-LCCF 20 round trong cùng một tiến trình (dùng `BenchmarkRunner` của `orchestrator/benchmark.py`), báo cáo tổng thời gian và RMSE để chắc chắn hai máy chạy ra cùng một kết quả (RMSE 0.9266 trên cả hai máy).

---

## 4. Cách chạy lại

```bash
# (Tùy chọn) bật phép đo Blob Storage [1b]: cần thư viện và connection string của Storage Account
pip install azure-storage-blob
export ETL_STORAGE_CONNECTION='<Portal → Storage account → Access keys → Connection string>'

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
| **SQLite + index** (hệ thống đang dùng) | 1044 KB | 46.2 / 97.4 ms | 16.4 / 22.2 ms |
| CSV | 766 KB | 31.6 / 59.6 ms | 4.6 / 6.7 ms |
| JSON | 2558 KB | 43.2 / 72.3 ms | 18.7 / 26.5 ms |
| NPZ nén theo cột | 124 KB | 25.8 / 30.8 ms | 0.2 / 0.4 ms |
| **CSR thưa (.npz)** | **62 KB** | 14.4 / 17.9 ms | 0.5 / 1.4 ms |

### 5.1b. Đọc ghi trên Azure Blob Storage (cùng 5 file) — rubric 3.1

| Định dạng | Dung lượng | **Từ laptop** (Việt Nam → East Asia): ghi / đọc | **Từ Azure VM** (cùng East Asia): ghi / đọc |
|---|---:|---:|---:|
| **SQLite + index** | 1044 KB | 1071.9 / 147.1 ms | **35.7 / 14.2 ms** |
| CSV | 766 KB | 545.2 / 85.2 ms | 31.4 / 11.4 ms |
| JSON | 2558 KB | 1722.8 / 167.8 ms | 59.4 / 21.0 ms |
| NPZ nén theo cột | 124 KB | 97.1 / 72.4 ms | 10.4 / 5.4 ms |
| **CSR thưa (.npz)** | **62 KB** | 91.9 / 71.8 ms | **8.5 / 5.2 ms** |
| Ping tới Blob (trung vị) | – | **71.1 ms** | **4.4 ms** |

Gộp 4 nơi lưu cho cùng file SQLite của Rạp 1 (1044 KB):

| Nơi lưu | Ai đọc ghi | Ghi | Đọc |
|---|---|---:|---:|
| Ổ đĩa laptop | Laptop | 46.2 ms | 16.4 ms |
| Ổ đĩa Azure VM (Managed Disk, IaaS) | VM | 97.4 ms | 22.2 ms |
| Azure Blob Storage (PaaS) | VM, cùng region | 35.7 ms | 14.2 ms |
| Azure Blob Storage (PaaS) | Laptop, qua Internet | 1071.9 ms | 147.1 ms |

### 5.2. Bộ nhớ khi nạp dữ liệu để train — rubric 3.4

| Rạp | Số đánh giá | Mật độ | Ma trận đầy đủ | **3 mảng (dùng khi train)** | Tiết kiệm | CSR (tham khảo) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 36.000 | 2.27% | 6196 KB | **422 KB** | 93.2% | 285 KB |
| 2 | 24.000 | 1.51% | 6196 KB | **281 KB** | 95.5% | 191 KB |
| 3 | 14.400 | 0.91% | 6196 KB | **169 KB** | 97.3% | 116 KB |
| 4 | 5.600 | 0.35% | 6196 KB | **66 KB** | 98.9% | 47 KB |

Cả hai dạng thưa đều chỉ giữ các ô có đánh giá, nên tiết kiệm hơn 90% so với ma trận đầy đủ. CSR nhỏ hơn 3 mảng một chút vì không phải lưu lặp `user_id` cho từng đánh giá.

### 5.3. Gói V gửi lên cloud (1682 × 32) — rubric 3.4

| Định dạng | Rạp 1 | Rạp 4 | Đóng gói Rạp 1 (laptop / VM) |
|---|---:|---:|---:|
| **JSON đầy đủ** (đang dùng) | 1197 KB | 1198 KB | 19.9 / 25.3 ms |
| JSON + gzip | 494 KB | 493 KB | 124.3 / 188.2 ms |
| JSON thưa | 1127 KB | 582 KB | 18.3 / 23.8 ms |
| JSON thưa + gzip | 466 KB | 240 KB | 118.2 / 176.7 ms |
| Nhị phân float32 | 210 KB | 210 KB | 0.03 / 0.02 ms |
| **Nhị phân float16** | **105 KB** | **105 KB** | 0.02 / 0.18 ms |

### 5.4. Laptop so với Azure VM — rubric 1.3

| Nhóm | Phép đo | Laptop | Azure VM |
|---|---|---:|---:|
| Đọc ghi | Đọc SQLite (Rạp 1) | 16.4 ms | 22.2 ms |
| Đọc ghi | Ghi SQLite (Rạp 1) | 46.2 ms | 97.4 ms |
| Đọc ghi | SQLite → CSR (Rạp 1) | 21.4 ms | 30.4 ms |
| Blob Storage | Ghi SQLite lên Blob (Rạp 1) | 1071.9 ms | 35.7 ms |
| Blob Storage | Đọc SQLite từ Blob (Rạp 1) | 147.1 ms | 14.2 ms |
| Blob Storage | Đọc CSR từ Blob (Rạp 1) | 71.8 ms | 5.2 ms |
| Tính toán | Train 1 round Rạp 1 (5 epoch) | 161.0 ms | 301.0 ms |
| Tính toán | Fed-LCCF 20 round | 2.40 s | 4.37 s |
| Tính toán | Nén V bằng gzip | 124.3 ms | 188.2 ms |
| Mạng | Độ trễ `/health` (trung vị) | 79.0 ms | 0.6 ms |
| Mạng | Tải V không nén (1076 KB) | 339.8 ms | 5.8 ms |
| Mạng | Tải V có gzip (482 KB) | 455.7 ms | 165.9 ms |

RMSE sau 20 round giống hệt nhau trên hai máy (**0.9266**): hai máy chỉ khác tốc độ, không khác kết quả.

![So sánh laptop và Azure VM](../io_benchmark_compare.png)

---

## 6. Phân tích

1. **Tính toán: laptop nhanh hơn VM khoảng 2 lần.** Laptop có 8 nhân đời mới, VM B2s v2 chỉ có 2 vCPU. Cloud không tự động nhanh hơn máy cá nhân về tính toán thuần. Lợi thế của cloud nằm ở chỗ khác: server chạy liên tục, có địa chỉ công khai để 4 rạp ở xa cùng kết nối, và có thể đổi sang gói VM mạnh hơn mà không phải mua phần cứng.
2. **Mạng mới là nút thắt.** Một round train ở rạp chỉ mất 0.16–0.3 s, trong khi tải V qua Internet đã mất khoảng 0.34 s, chưa tính chiều gửi lên. Thời gian truyền lớn hơn thời gian tính, nên tối ưu đường truyền mang lại nhiều hơn tối ưu tính toán.
3. **Gzip phản tác dụng trên VM nhỏ.** Gzip giảm 55% dung lượng V, nhưng nén ở mức cao tốn CPU: tải V trong VM tăng từ 5.8 ms lên 166 ms, qua Internet tăng từ 340 ms lên 456 ms.
4. **SQLite chưa phải định dạng nhanh nhất** về đọc (16.4 ms so với 0.5 ms của CSR), nhưng chỉ phải đọc một lần lúc khởi động và có ưu điểm truy vấn, cập nhật từng dòng, phù hợp với dữ liệu rạp phát sinh liên tục.
5. **Blob Storage nhanh hay chậm là do khoảng cách mạng, không phải do bản thân dịch vụ.** Cùng file SQLite 1 MB, gọi từ VM cùng region thì ghi 36 ms, đọc 14 ms. Gọi từ laptop qua Internet thì ghi 1072 ms, đọc 147 ms, chậm hơn **10–30 lần**. Ping tới Blob từ VM chỉ 4 ms, từ laptop là 71 ms.
6. **Ứng dụng đặt cùng region thì dùng Blob không bị thiệt so với ổ đĩa.** Từ VM, đọc file SQLite từ Blob (14 ms) nhanh ngang đọc và phân tích file đó trên ổ đĩa VM (22 ms). Như vậy có thể để dữ liệu ở dịch vụ lưu trữ dùng chung, bền và mở rộng được, thay vì gắn chặt vào ổ đĩa của một máy.
7. **Qua mạng xa, file càng nhỏ càng có lợi.** Từ laptop, file CSR 62 KB chỉ mất khoảng 72–92 ms, xấp xỉ một lần ping. File JSON 2.5 MB mất 1.7 s để ghi. Định dạng gọn (CSR, NPZ) đáng giá nhất khi dữ liệu phải đi qua Internet.

## 7. Giải pháp tối ưu — rubric 3.4

| Giải pháp | Hiện trạng | Hiệu quả đo được |
|---|---|---|
| Lưu mỗi rạp một file SQLite, có index theo `user_id` | ✅ Đã áp dụng | Đọc một lần khoảng 17–23 ms, cập nhật từng dòng được |
| Nạp dữ liệu **dạng thưa** (3 mảng user, item, rating) để train | ✅ Đã áp dụng | Giảm **93–99%** RAM so với ma trận đầy đủ (6196 KB → 66–422 KB) |
| Gửi V dạng **thưa** (chỉ phim có người xem) | ✅ Có tùy chọn `--sparse-upload` | Rạp 4 giảm từ 1198 KB xuống 582 KB (không dùng chung được với DP) |
| **Tắt gzip hoặc giảm mức nén** trên server | 🔧 Đề xuất | Tải V trong cloud 165 ms → 6 ms |
| Gửi V dạng **nhị phân float16** thay vì JSON | 🔧 Đề xuất | 1197 KB → 105 KB (nhỏ hơn 11 lần), đóng gói gần như tức thời |
| Đặt server ở **region gần các rạp** | ✅ Đã chọn East Asia | Central India chậm hơn **29%** cho 20 round (mục 9) |
| Đặt **ứng dụng cùng region với Blob Storage** (VM, Function App và Storage đều ở East Asia) | ✅ Đã áp dụng | Đọc file 1 MB: 147 ms (qua Internet) → 14 ms (cùng region) |
| Lưu và truyền dữ liệu qua mạng bằng **định dạng gọn** (CSR/NPZ) thay vì JSON | 🔧 Đề xuất | Ghi lên Blob từ xa: 1723 ms (JSON) → 92 ms (CSR) |

## 8. Hạn chế của phép đo

- Dữ liệu nhỏ (khoảng 5 MB) nên các phép đo đọc ghi ở mức mili giây, dễ bị ảnh hưởng bởi việc máy đang bận. Đã giảm ảnh hưởng bằng cách chạy nhiều lần (đọc 7 lần, ghi 3 lần) và lấy trung vị.
- Phép đo mạng trên VM dùng `localhost`, chỉ thể hiện chi phí xử lý của server, không có độ trễ mạng. Độ trễ giữa các region được đo riêng ở mục 9.
- Thời gian đọc ghi ổ đĩa ([1]) gồm cả bước chuyển dữ liệu sang định dạng, còn thời gian Blob ([1b]) chỉ là truyền file có sẵn. Hai loại số này cho biết chi phí của từng bước, không nên cộng hay so trực tiếp như cùng một phép đo.
- Blob chỉ đo với file khoảng 0.06–2.5 MB. Với file lớn hơn nhiều, băng thông sẽ quan trọng hơn độ trễ, và tỉ lệ chênh lệch giữa hai nơi gọi có thể khác.
- Laptop và VM khác kiến trúc CPU (arm64 và x86_64) và phiên bản Python (3.14 và 3.12), nên so sánh phản ánh **cấu hình cụ thể** chứ không phải mọi laptop và mọi VM.

---

## 9. Độ trễ khi đặt server ở region khác — rubric 3.3

### 9.1. Thiết kế thí nghiệm

- **Câu hỏi:** cùng 4 rạp ở Việt Nam, đặt server tổng hợp ở region xa hơn thì mỗi round federated chậm đi bao nhiêu?
- **Hai server giống hệt nhau**, chỉ khác region:

| | Server 1 (đang dùng) | Server 2 (dựng để thí nghiệm) |
|---|---|---|
| Region | **East Asia** (Hong Kong) | **Central India** (Pune) |
| VM | Standard B2s v2, Ubuntu 24.04 | Standard B2s v2, Ubuntu 24.04 |
| Code | Cùng commit trên `main` | Cùng commit trên `main` |
| Phía client | Laptop ở Việt Nam chạy 4 rạp | Như bên trái |

- **Lý do chọn Central India:** gói Azure for Students chỉ cho phép một số region (chính sách *Allowed resource deployment regions*): Central India, East Asia, India South Central, Japan East, Korea Central. Central India là region xa Việt Nam nhất trong danh sách này. West Europe bị chính sách chặn.
- **Đo cùng thời điểm** (cách nhau 1 phút), **cùng cấu hình train** (20 round, 5 epoch mỗi round, DP σ = 0.05, τ = 5, cùng seed), nên khác biệt chỉ đến từ vị trí server.

### 9.2. Dựng server ở region thứ hai

Tạo VM trên Azure Portal (*Virtual machines → Create*), Resource Group `Fedlccf_group`, region Central India, size B2s v2, xác thực bằng SSH public key. Ở tab **Advanced → Custom data**, dán script [`deploy/azure_vm_custom_data.sh`](../deploy/azure_vm_custom_data.sh): khi VM khởi động lần đầu, script tự cài Python, clone repo, cài thư viện và chạy server thành service systemd ở port 8000. Sau khi tạo, mở inbound port 8000 trong *Networking*.

```bash
# deploy/azure_vm_custom_data.sh (rút gọn)
apt-get install -y python3-venv git
sudo -u azureuser bash -c 'git clone https://github.com/ntHB27/Project_BT_08_IS402R11.git app && cd app \
    && python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt'
# tạo /etc/systemd/system/fedlccf-server.service chạy: python -m cloud_server.server --host 0.0.0.0 --port 8000
systemctl enable --now fedlccf-server
```

Server sẵn sàng khoảng 8 phút sau khi tạo VM (thời gian cài thư viện). Đo xong, VM test được **xóa** cùng ổ đĩa, card mạng, IP, NSG và VNet để không tốn credit.

**Hạn chế gặp phải với gói Azure for Students:** tài khoản chỉ có quyền ở cấp Resource Group nên không tạo được Resource Group mới; tính năng auto-shutdown không bật được (thiếu quyền đăng ký `Microsoft.DevTestLab` ở cấp subscription); chỉ được chọn 5 region châu Á.

### 9.3. Pipeline đo và code

```
Laptop (4 rạp, Việt Nam)
  ├─ region_latency.py --server eastasia=...  --server centralindia=...
  │    với mỗi server:
  │      [a] measure_network  : GET /health ×30, GET V (1.1 MB, không nén) ×7
  │      [b] run_training     : chạy 4 client_agent thật, 20 round, tới server đó
  │                             → đọc log: "Round r/20 ... Train=x s | Total=y s"
  └─→ region_latency.json + region_latency.png + region_latency_rounds.png
```

Script: [`orchestrator/region_latency.py`](../orchestrator/region_latency.py).

- **[a] Mạng** dùng lại hàm `http_get` của `io_benchmark.py` (bấm giờ bằng `time.perf_counter()`, lấy trung vị).
- **[b] Train** khởi chạy 4 tiến trình `client_ml.client_agent` thật, giống hệt khi vận hành, và đọc thời gian mỗi round từ log của client:

```python
# orchestrator/region_latency.py
ROUND_RE = re.compile(r"Client (\d) \[Round (\d+)/\d+\].*Train=([\d.]+)s \| Total=([\d.]+)s")
...
# Một round kết thúc khi rạp chậm nhất nhận được V mới: lấy Total lớn nhất của 4 rạp trong round đó
round_total = [max(x["total"] for x in per_round[r]) for r in sorted(per_round)]
round_train = [max(x["train"] for x in per_round[r]) for r in sorted(per_round)]
comm = [t - tr for t, tr in zip(round_total, round_train)]   # truyền dữ liệu + chờ đồng bộ
```

`Total` của mỗi round do client tự đo, gồm: train cục bộ, gửi V lên, chờ server đủ 4/4 rạp, tải V toàn cục về. `Total − Train` là phần tốn cho **truyền dữ liệu và chờ đồng bộ**.

- Script kiểm tra mỗi server đang ở round 1 trước khi chạy (server phải vừa khởi động lại), để các lần đo bắt đầu như nhau.
- Model của các rạp được lưu vào thư mục tạm nên không ảnh hưởng hệ thống đang chạy.

### 9.4. Cách chạy lại

```bash
# Trên mỗi VM: đưa server về round 1
sudo systemctl restart fedlccf-server

# Trên máy đóng vai 4 rạp
python -m orchestrator.region_latency \
    --server eastasia=http://<IP East Asia>:8000 \
    --server centralindia=http://<IP Central India>:8000 \
    --rounds 20 --dp-sigma 0.05 --dp-count-sigma 5
```

Có thể truyền thêm bao nhiêu `--server` tùy ý. Thêm `--skip-training` để chỉ đo mạng.

### 9.5. Kết quả

Số liệu gốc: [`region_latency.json`](../region_latency.json), đo ngày 28/11/2026.

| Phép đo | East Asia (Hong Kong) | Central India (Pune) | Central India / East Asia |
|---|---:|---:|---:|
| Độ trễ `/health`: trung vị (p95) | **108.3 ms** (118.3) | **169.5 ms** (183.2) | ×1.57 |
| Tải V toàn cục 1.1 MB (trung vị) | 442.7 ms | 676.6 ms | ×1.53 |
| Thời gian 1 round (trung vị) | 3.01 s | 3.51 s | ×1.17 |
| Trong đó: train cục bộ | 0.24 s | 0.29 s | gần bằng |
| Trong đó: truyền dữ liệu + chờ đồng bộ | 2.77 s | 3.25 s | ×1.17 |
| **Tổng 20 round** | **51.7 s** | **66.7 s** | **×1.29** |
| RMSE cuối (Rạp 1 / 2 / 3 / 4) | 1.0526 / 1.0424 / 1.0378 / 0.9643 | **giống hệt** | – |

![Độ trễ theo region](../region_latency.png)

![Thời gian từng round theo region](../region_latency_rounds.png)

### 9.6. Phân tích

1. **Server ở xa thì chậm hơn rõ rệt:** độ trễ mỗi request tăng 57%, tổng thời gian train 20 round tăng 29% (thêm 15 giây).
2. **Phần lớn thời gian mỗi round là truyền dữ liệu và chờ**, không phải tính toán: khoảng 2.8–3.3 s so với 0.25 s train. Vì vậy vị trí server (độ trễ mạng) ảnh hưởng trực tiếp tới tốc độ cả hệ thống.
3. **Region không ảnh hưởng độ chính xác:** RMSE của hai lần train trùng khớp tới 4 chữ số thập phân, vì thuật toán và dữ liệu giống nhau, chỉ đường truyền khác.
4. **Region xa kém ổn định hơn:** ở lần đo thử đầu tiên tới Central India, từ round 15 mạng bị nghẽn tạm thời và mỗi round kéo dài khoảng 14 s (không có lỗi trong log, đo lại mạng ngay sau đó thì đã bình thường). Lần đo chính thức ở bảng trên không gặp hiện tượng này. Đường truyền dài đi qua nhiều chặng mạng hơn nên dễ bị dao động.
5. **Kết luận chọn region:** đặt server ở **East Asia** là hợp lý nhất cho các rạp ở Việt Nam trong số region gói Students cho phép. Nếu triển khai thật, có thể cân nhắc **Southeast Asia (Singapore)** nếu được phép, hoặc đặt server ở region gần nơi có nhiều chi nhánh nhất.

### 9.7. Hạn chế

- Chỉ so được 2 region châu Á do chính sách của gói Students. Với region ở Mỹ hoặc châu Âu, chênh lệch dự kiến lớn hơn nhiều.
- Thời gian mỗi round còn gồm thời gian **chờ đồng bộ** (server đợi đủ 4 rạp) và **chu kỳ hỏi lại** của client (`poll_interval` 1 s), nên `Total − Train` lớn hơn thời gian truyền thuần. Phần chờ này giống nhau ở hai region nên vẫn so sánh được.
- Cả 4 rạp chạy trên cùng một laptop, chung một đường mạng. Trong thực tế mỗi rạp có đường truyền riêng.
- Kết quả phụ thuộc mạng tại thời điểm đo. Hai region được đo liền nhau để giảm ảnh hưởng này.

---

## 10. ETL tự động trên Azure — rubric 3.2

### 10.1. Bài toán

Trước đây dữ liệu cho 4 rạp được chuẩn bị **bằng tay**: tải MovieLens 100K về máy, chạy `python -m data.preprocess_data`, rồi copy các file SQLite cho từng rạp. Mục này tự động hóa toàn bộ quy trình đó trên Azure theo mô hình **ETL**:

| Bước | Làm gì | Trước đây | Bây giờ |
|---|---|---|---|
| **E**xtract | Lấy dữ liệu thô | Tải tay | Function tự tải từ nguồn (GroupLens) theo lịch |
| **T**ransform | Đánh số lại, chia 80/20, chia Non-IID cho 4 rạp, tạo SQLite | Gõ lệnh trên máy | Function tự chạy `preprocess_data.run_pipeline` |
| **L**oad | Lưu kết quả để các rạp dùng | Copy tay | Ghi vào Azure Blob Storage `processed/` |

### 10.2. Kiến trúc

```
 ⏰ etl_collect (Timer, 02:00 UTC hằng ngày)      👤 upload tay (Portal / CLI)
        │ tải ml-100k.zip từ GroupLens                    │
        ▼                                                 ▼
 ┌─────────────── Azure Blob Storage (PaaS) ───────────────────────────────┐
 │  raw/ml-100k.zip   (metadata: sha256, nguồn, thời điểm tải)              │
 └────────┬────────────────────────────────────────────────────────────────┘
          │  có file mới / file thay đổi?  ← ⏰ etl_sweep (Timer, mỗi 10 phút)
          ▼
 ┌─────────────── Azure Function App (FaaS, Flex Consumption) ─────────────┐
 │  transform_load(): giải nén → run_pipeline() → 4 DB rạp + test + mapping │
 └────────┬────────────────────────────────────────────────────────────────┘
          ▼
 ┌─────────────── Azure Blob Storage ──────────────────────────────────────┐
 │  processed/client_1..4.db, test.db, test.csv, item_mapping.json,         │
 │           manifest.json (thời gian từng bước, số dòng, sha256 từng file)  │
 └─────────────────────────────────────────────────────────────────────────┘
 🌐 etl_run    (HTTP, có key): chạy ETL ngay, trả kết quả JSON
 🌐 etl_status (HTTP, có key): trả manifest.json của lần chạy gần nhất
```

| Thành phần Azure | Tên | Loại dịch vụ | Vai trò |
|---|---|---|---|
| Storage Account | `fedlccfetl…`, East Asia, Standard LRS | **PaaS** | Lưu dữ liệu thô (`raw`) và dữ liệu đã xử lý (`processed`) |
| Function App | `fedlccf-etl-1502`, East Asia, **Flex Consumption**, Python 3.12, Linux | **FaaS** | Chạy ETL theo lịch hoặc theo yêu cầu, chỉ tính tiền khi chạy |

**Không dùng Event Grid / Blob trigger:** tài khoản của nhóm chỉ có quyền trong Resource Group, không đăng ký được dịch vụ Event Grid ở cấp subscription. Hàm `etl_sweep` quét `raw/` mỗi 10 phút thay cho Blob trigger, kết quả tương đương (độ trễ tối đa 10 phút).

### 10.3. Code

Thư mục [`etl_function/`](../etl_function):

| File | Vai trò |
|---|---|
| [`etl_core.py`](../etl_function/etl_core.py) | Logic ETL, **không phụ thuộc nơi lưu**: chạy được với Blob trên Azure và với thư mục trên máy (để kiểm thử) |
| [`function_app.py`](../etl_function/function_app.py) | 4 Azure Function và lớp `BlobStore` đọc/ghi Blob Storage |
| `requirements.txt`, `host.json` | Thư viện (cùng phiên bản với dự án) và cấu hình Function (timeout 10 phút) |
| `prepare.sh` | Copy `data/preprocess_data.py` vào gói deploy, nên **không viết lại** logic tiền xử lý |

Logic chính (`etl_core.py`):

```python
def run_etl(store, source_url=SOURCE_URL, force=False):
    """Full E -> T -> L. Transform+Load only runs when the raw archive changed (or force)."""
    ext = extract(store, source_url, force=force)          # E: tải nguồn, bỏ qua nếu sha256 không đổi
    if force or needs_processing(store):                   # so sha256 của raw/ với manifest.json
        return {"extract": ext, "transform_load": transform_load(store)}   # T + L
    return {"extract": ext, "transform_load": "skipped (processed/ already up to date)"}

def transform_load(store, raw_name=RAW_BLOB, seed=42):
    archive = store.get(RAW_CONTAINER, raw_name)
    ...  # giải nén vào thư mục tạm
    run_pipeline(raw_dir=raw_dirs[0], output_dir=tmp / "out", seed=seed)   # dùng lại data/preprocess_data.py
    for name in OUTPUT_FILES:                                              # ghi từng file + sha256 + số dòng
        store.put(PROCESSED_CONTAINER, name, data, {"sha256": ..., "source_sha256": digest})
    store.put(PROCESSED_CONTAINER, "manifest.json", ...)                   # nhật ký lần chạy
```

Các trigger (`function_app.py`):

```python
@app.timer_trigger(arg_name="timer", schedule="0 0 2 * * *")      # E+T+L hằng ngày
def etl_collect(timer): etl_core.run_etl(BlobStore(), ...)

@app.timer_trigger(arg_name="timer", schedule="0 */10 * * * *")   # phát hiện file upload tay
def etl_sweep(timer):
    store = BlobStore()
    if etl_core.needs_processing(store):
        etl_core.transform_load(store)

@app.route(route="etl/run", auth_level=func.AuthLevel.FUNCTION)  # chạy ngay khi cần (demo)
def etl_run(req): ...
```

**Tính idempotent:** mỗi file thô được gắn mã băm SHA-256. Nếu nguồn không đổi, bước Extract không ghi lại, và Transform không chạy lại. Nhờ vậy timer chạy hằng ngày hay 10 phút một lần cũng không tốn tài nguyên khi không có dữ liệu mới.

### 10.4. Dựng trên Azure Portal

1. **Storage Account:** *Storage accounts → Create*, Resource Group `Fedlccf_group`, East Asia, Standard, LRS. Tạo 2 container *Private*: `raw` và `processed`.
2. **Function App:** *Function App → Create → Flex Consumption*, Python 3.12, East Asia, chọn Storage Account ở bước 1, xác thực storage bằng *Secrets*.
3. **Deploy code:** chạy `etl_function/prepare.sh`, rồi trong VS Code (extension *Azure Functions*) chuột phải Function App → *Deploy to Function App* → thư mục `etl_function`. Azure tự cài thư viện từ `requirements.txt`. Repo đã có sẵn `.vscode/settings.json` (`deploySubpath: etl_function`).
4. **Chạy lần đầu:** *Function App → etl_run → Get function URL* → mở URL trong trình duyệt.

Có thể chạy thử ETL trên máy, không cần Azure, với thư mục thay cho Blob:

```bash
python -m etl_function.etl_core --local-root /tmp/etl     # lần 1: tải + xử lý; lần 2: bỏ qua vì không đổi
```

### 10.5. Kết quả

Lần chạy đầu trên Azure (gọi `etl_run`, ngày 28/11/2026, Function App Flex Consumption 2048 MB, East Asia):

| Bước | Thời gian | Kết quả |
|---|---:|---|
| Extract: tải `ml-100k.zip` từ GroupLens vào `raw/` | 2.92 s | 4.924.029 byte, sha256 `50d2a982…` |
| Transform: `run_pipeline` | 5.19 s | 80/20 split, chia 4 rạp, tạo SQLite có index |
| Load: ghi 7 file vào `processed/` | 0.25 s | Xem bảng dưới |
| **Tổng Transform + Load** | **5.80 s** | – |

| File trong `processed/` | Số dòng | Dung lượng |
|---|---:|---:|
| `client_1.db` | 36.000 | 2.428.928 B |
| `client_2.db` | 24.000 | 1.613.824 B |
| `client_3.db` | 14.400 | 974.848 B |
| `client_4.db` | 5.600 | 401.408 B |
| `test.db` | 20.000 | 1.347.584 B |
| `test.csv` | 20.000 | 435.556 B |
| `item_mapping.json` | 1.682 phim | 278.173 B |

Lần chạy thử trên laptop (chế độ thư mục): lần 1 tải 2.48 s + xử lý 2.63 s; **lần 2 bỏ qua cả hai bước** vì dữ liệu nguồn không đổi.

**Đối chiếu với dữ liệu đang dùng:** `test.csv` và `item_mapping.json` do ETL trên Azure tạo ra có SHA-256 **trùng khớp** với file trong repo. Các file `.db` có **cùng kích thước từng byte** với file trong repo (mã băm file SQLite khác nhau do header lưu thông tin riêng của mỗi lần tạo). Khi chạy pipeline trên macOS, cách chia khách cho 4 rạp hơi khác (ví dụ Rạp 1 có 314 thay vì 313 khách, tổng số đánh giá không đổi): bước chia Non-IID dùng bộ giải tối ưu MILP của SciPy, và lời giải có thể khác nhau giữa các nền tảng. Chạy ETL cố định trên cloud (Linux) giúp **kết quả nhất quán** cho mọi lần chạy.

### 10.6. Phân tích

- **Tự động hoàn toàn:** không ai phải gõ lệnh. Nguồn mới thì `etl_collect` tự lấy; có người upload file thô vào `raw/` thì `etl_sweep` tự xử lý trong vòng 10 phút.
- **Chi phí gần như bằng 0:** Flex Consumption chỉ tính tiền trong khoảng 6 giây mỗi lần xử lý. Storage vài MB. Không cần VM chạy liên tục cho việc này.
- **Đủ 3 mô hình dịch vụ cho rubric 1.4:** **IaaS** (VM chạy server federated), **PaaS** (Blob Storage), **FaaS** (Azure Functions).
- **Bảo mật:** HTTP trigger yêu cầu function key. Container `raw` và `processed` để *Private*, không truy cập công khai.

### 10.7. Hạn chế

- **ETL ở đây là bước chuẩn bị dữ liệu cho mô phỏng:** một bộ dữ liệu chung được chia cho 4 rạp. Trong hệ thống thật, mỗi rạp đã sẵn có dữ liệu khách của mình và nên chạy ETL **trên storage riêng của rạp**. Dữ liệu khách không được tập trung về một nơi, đúng với mục tiêu bảo mật của đề.
- **Gói Azure for Students hạn chế quyền:** phải nhờ chủ subscription đăng ký `Microsoft.Web` và `Microsoft.App` mới tạo được Function App. **Application Insights không hỗ trợ** nên không có biểu đồ giám sát; kết quả được ghi vào `manifest.json` và xem qua `etl_status`.
- **Không có Blob trigger thời gian thực** (cần Event Grid ở cấp subscription). Dùng timer quét 10 phút thay thế.
- MovieLens 100K là dữ liệu tĩnh nên `etl_collect` chỉ thật sự xử lý ở lần đầu. Cơ chế này phát huy tác dụng khi nguồn được cập nhật thường xuyên, ví dụ log bán vé hằng ngày.

