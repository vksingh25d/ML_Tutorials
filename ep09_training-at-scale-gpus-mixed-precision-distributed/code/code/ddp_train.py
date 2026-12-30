import os, sys, time
import torch, torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from common import load_xy, torch_mlp, auc, MODELS


def worker(rank, world):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", rank=rank, world_size=world)  # "nccl" on GPUs
    torch.set_num_threads(2)                 # each worker = one "device"
    torch.manual_seed(42)
    xtr, ytr, xva, yva, _ = load_xy()
    ds = TensorDataset(torch.tensor(xtr), torch.tensor(ytr))
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, seed=42)
    loader = DataLoader(ds, batch_size=1024, sampler=sampler)
    model = DDP(torch_mlp(width=512))        # same weights on every rank
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 * world ** 0.5)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    start = time.perf_counter()
    for epoch in range(3):
        sampler.set_epoch(epoch)             # new shuffle each epoch
        for xb, yb in loader:
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()                  # gradients all-reduced here
            opt.step()
    secs = (time.perf_counter() - start) / 3
    print(f"rank {rank}: {len(sampler):,} rows/epoch, last loss {loss.item():.3f}")
    dist.barrier()
    if rank == 0:
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(xva))).squeeze(1)
        torch.save(model.module.state_dict(), MODELS / "churn_mlp_torch.pt")
        print(f"world={world}: {len(ds) / secs:,.0f} rows/s, val AUC {auc(yva, p)}")
    dist.destroy_process_group()


if __name__ == "__main__":
    MODELS.mkdir(parents=True, exist_ok=True)
    world = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    mp.spawn(worker, args=(world,), nprocs=world)
