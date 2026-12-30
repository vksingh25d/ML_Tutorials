import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from common import SHARDS, FEATURES, LABEL


class ParquetStream(IterableDataset):
    """Stream Parquet shards batch by batch - never load the whole table."""
    def __init__(self, files, batch=4096):
        self.files, self.batch = files, batch

    def __iter__(self):
        info = get_worker_info()
        wid, n = (info.id, info.num_workers) if info else (0, 1)
        for f in self.files[wid::n]:                  # each worker: own shards
            for rb in pq.ParquetFile(f).iter_batches(self.batch):
                t = rb.to_pandas()
                yield (torch.tensor(t[FEATURES].values, dtype=torch.float32),
                       torch.tensor(t[LABEL].values, dtype=torch.float32))


files = sorted(SHARDS.glob("*.parquet"))
loader = DataLoader(ParquetStream(files), batch_size=None, num_workers=4)
rows = batches = 0
for xb, yb in loader:
    rows, batches = rows + len(xb), batches + 1
print(f"Streamed {rows:,} rows in {batches} batches from {len(files)} shards")
print("Batch shape:", tuple(xb.shape), xb.dtype)
