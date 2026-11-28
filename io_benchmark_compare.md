| Nhóm | Phép đo | laptop | azure-vm |
|---|---|---:|---:|
| Đọc ghi dữ liệu | Đọc SQLite (Rạp 1) (ms) | 16.645 | 22.506 |
| Đọc ghi dữ liệu | Ghi SQLite (Rạp 1) (ms) | 45.598 | 97.558 |
| Đọc ghi dữ liệu | SQLite → ma trận CSR (Rạp 1) (ms) | 27.894 | 30.143 |
| Tính toán | Train 1 round Rạp 1 (5 epoch) (ms) | 148.71 | 297.896 |
| Tính toán | Fed-LCCF 20 round (s) | 2.434 | 4.37 |
| Tính toán | Nén V bằng gzip (ms) | 125.237 | 187.985 |
| Mạng | Độ trễ /health (trung vị) (ms) | 106.85 | 0.6 |
| Mạng | Tải V không nén (ms) | 445.26 | 5.93 |
| Mạng | Tải V có gzip (ms) | 565.71 | 165.45 |

- **laptop**: Darwin 24.6.0, arm64, 8 CPU, Python 3.14.0, đo lúc 2026-11-28 14:14:31
- **azure-vm**: Linux 7.0.0-1020-azure, x86_64, 2 CPU, Python 3.12.3, đo lúc 2026-11-28 07:46:23
