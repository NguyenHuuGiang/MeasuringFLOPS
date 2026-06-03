import numpy as np
import time

N = 2000
A = np.random.randn(N, N).astype(np.float32)

# --- 1. WARM-UP (Chạy khởi động để hệ thống ổn định) ---
_ = np.dot(A, A)

# --- 2. BENCHMARK LOOP ---
num_runs = 100
times = []

for _ in range(num_runs):
    t_start = time.perf_counter()
    _ = np.dot(A, A)
    t_end = time.perf_counter()
    times.append(t_end - t_start)

# Lấy thời gian trung bình (hoặc dùng min(times) để lấy hiệu năng đỉnh cao nhất)
avg_elapsed = np.mean(times)

# --- 3. TÍNH GFLOPS ---
# Tổng số phép tính FLOPS cho nhân ma trận: 2 * N^3 - N^2
total_flops = 2 * (N ** 3) - (N ** 2)
gflops = total_flops / avg_elapsed / 1e9

print(f"Kích thước ma trận: {N}x{N}")
print(f"Thời gian chạy trung bình ({num_runs} lần): {avg_elapsed:.4f} giây")
print(f"Hiệu năng thực tế: {gflops:.2f} GFLOPS")