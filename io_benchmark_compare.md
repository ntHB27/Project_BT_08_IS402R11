| Nhóm | Phép đo | laptop | azure-vm |
|---|---|---:|---:|
| Đọc ghi dữ liệu | Đọc SQLite (Rạp 1) (ms) | 16.437 | 22.228 |
| Đọc ghi dữ liệu | Ghi SQLite (Rạp 1) (ms) | 46.153 | 97.36 |
| Đọc ghi dữ liệu | SQLite → ma trận CSR (Rạp 1) (ms) | 21.354 | 30.444 |
| Blob Storage | Ghi SQLite lên Blob (Rạp 1) (ms) | 1071.86 | 35.696 |
| Blob Storage | Đọc SQLite từ Blob (Rạp 1) (ms) | 147.089 | 14.186 |
| Blob Storage | Đọc CSR từ Blob (Rạp 1) (ms) | 71.832 | 5.212 |
| Tính toán | Train 1 round Rạp 1 (5 epoch) (ms) | 160.956 | 300.997 |
| Tính toán | Fed-LCCF 20 round (s) | 2.395 | 4.37 |
| Tính toán | Nén V bằng gzip (ms) | 124.255 | 188.183 |
| Mạng | Độ trễ /health (trung vị) (ms) | 78.99 | 0.62 |
| Mạng | Tải V không nén (ms) | 339.82 | 5.84 |
| Mạng | Tải V có gzip (ms) | 455.68 | 165.87 |

- **laptop**: Darwin 24.6.0, arm64, 8 CPU, Python 3.14.0, đo lúc 2026-11-29 11:00:49
- **azure-vm**: Linux 7.0.0-1020-azure, x86_64, 2 CPU, Python 3.12.3, đo lúc 2026-11-29 04:12:04
