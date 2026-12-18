import sys

print("python", sys.version.split()[0])
try:
    import torch
except Exception as e:
    print("TORCH IMPORT FAILED:", repr(e))
    sys.exit(1)

print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("cudnn", torch.backends.cudnn.version())
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("VERDICT: NO GPU SEEN BY TORCH")
    sys.exit(2)

name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print("device", name, "| capability", cap)
print("total_mem_gb", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

try:
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    b = (a @ a).float()
    print("bf16 matmul OK, mean", round(float(b.mean()), 4))
except Exception as e:
    print("BF16 MATMUL FAILED:", repr(e))
    sys.exit(3)

print("VERDICT: GPU READY FOR MEDGEMMA 2")
