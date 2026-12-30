import os
import torch, torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from common import torch_mlp


def worker(rank, world):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29501")
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(42)
    mesh = init_device_mesh("cpu", (world,))      # "cuda" on GPUs
    model = torch_mlp(width=2048)
    full = sum(p.numel() for p in model.parameters())
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            fully_shard(layer, mesh=mesh)         # shard each layer
    fully_shard(model, mesh=mesh)
    mine = sum(p.to_local().numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randn(256, 8), torch.rand(256).round()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(x).squeeze(1), y)
    loss.backward()
    opt.step()
    print(f"rank {rank}: holds {mine:,} of {full:,} params "
          f"({mine / full:.0%}), loss {loss.item():.3f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4,), nprocs=4)
