| Nhóm | Phép đo | laptop | azure-vm |
|---|---|---:|---:|
| Đọc ghi dữ liệu | Đọc SQLite (Rạp 1) (ms) | 30.266 | 24.244 |
| Đọc ghi dữ liệu | Ghi SQLite (Rạp 1) (ms) | 99.149 | 96.245 |
| Đọc ghi dữ liệu | SQLite → ma trận CSR (Rạp 1) (ms) | 49.668 | 32.488 |
| Tính toán | Train 1 round Rạp 1 (5 epoch) (ms) | 436.309 | 309.686 |
| Tính toán | Fed-LCCF 20 round (s) | 6.09 | 4.411 |
| Tính toán | Nén V bằng gzip (ms) | 170.788 | 188.172 |
| Mạng | Độ trễ /health (trung vị) (ms) | 78.63 | 0.61 |
| Mạng | Tải V không nén (ms) | 487.83 | 6.31 |
| Mạng | Tải V có gzip (ms) | 464.33 | 165.72 |

- **laptop**: Windows 11, AMD64, 16 CPU, Python 3.14.6, đo lúc 2026-11-28 23:10:30
- **azure-vm**: Linux 7.0.0-1020-azure, x86_64, 2 CPU, Python 3.12.3, đo lúc 2026-11-28 16:08:24
