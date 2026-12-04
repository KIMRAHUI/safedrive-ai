"""0번: GPU와 CUDA가 잡히는지 확인합니다 (5초)."""
import torch

print("torch", torch.__version__)
print("CUDA 사용 가능:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU:", p.name, f"/ VRAM {p.total_memory / 1024**3:.1f} GB")
    x = torch.randn(2048, 2048, device="cuda")
    print("행렬 곱 시험:", (x @ x).shape, "OK")
else:
    print("CUDA를 못 찾았습니다. NVIDIA 드라이버 업데이트 후 다시 실행하세요.")
