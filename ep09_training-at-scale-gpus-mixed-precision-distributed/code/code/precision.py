import torch

for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt)
    print(f"{str(dt):15} bits={fi.bits:2}  max={fi.max:.1e}  eps={fi.eps:.1e}")

revenue = torch.tensor([70_000.0])     # one big order, in USD
print("float16 :", revenue.half().item())       # overflows!
print("bfloat16:", revenue.bfloat16().item())   # same range as float32

grad = torch.tensor([1e-8])            # a tiny gradient
print("tiny grad in fp16:", grad.half().item())    # underflows to 0
print(f"scaled x 65536   : {(grad * 65536).half().item():.2e}")  # survives
