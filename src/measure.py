from ultralytics import YOLO
import torch
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
dummy = torch.randn(1, 3, 640, 640).to(device)
model = YOLO("yolo11n.pt").model.to(device)

model.eval()
with torch.no_grad():

    # Warm-up
    for _ in range(50):
        _ = model(dummy)

    # Đo 100 lần
    times = []
    for _ in range(100):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.time()
        _ = model(dummy)
        if device == 'cuda':
            torch.cuda.synchronize()
        times.append(time.time() - start)

avg_time = sum(times) / len(times)
achieved_gflops = 6.6 / avg_time

print(f"Thời gian trung bình: {avg_time*1000:.2f} ms")
print(f"Achieved GFLOPS: {achieved_gflops:.1f} GFLOPS")