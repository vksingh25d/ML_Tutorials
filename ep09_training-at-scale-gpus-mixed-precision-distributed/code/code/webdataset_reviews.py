import json, random
import webdataset as wds
from common import DATA

reviews = [json.loads(l) for l in open(DATA / "bronze" / "reviews.json")]
(DATA / "wds").mkdir(exist_ok=True)
pattern = str(DATA / "wds" / "reviews-%04d.tar")
with wds.ShardWriter(pattern, maxcount=10_000, verbose=0) as sink:     # tar shards
    for r in reviews:
        sink.write({"__key__": f"r{r['review_id']:07d}",
                    "txt": r["text"], "cls": int(r["rating"] >= 4)})

urls = str(DATA / "wds" / "reviews-{0000..0009}.tar")
ds = (wds.WebDataset(urls, shardshuffle=False)
      .decode().to_tuple("txt", "cls").shuffle(1000, rng=random.Random(42)))
for text, label in ds:
    print("Sample ->", repr(text[:52]), "| positive =", label)
    break
print("Reviews in shards:", sum(1 for _ in wds.WebDataset(urls, shardshuffle=False)))
