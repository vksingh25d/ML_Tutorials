import pyarrow.parquet as pq
import tensorflow as tf
from common import SHARDS, DATA, FEATURES, LABEL

out = DATA / "gold" / "tfrecord"
out.mkdir(parents=True, exist_ok=True)
for i, f in enumerate(sorted(SHARDS.glob("*.parquet"))):   # Parquet -> TFRecord
    t = pq.read_table(f).to_pandas()
    with tf.io.TFRecordWriter(str(out / f"churn-{i:03d}.tfrecord")) as w:
        for x, y in zip(t[FEATURES].values, t[LABEL].values):
            ex = tf.train.Example(features=tf.train.Features(feature={
                "x": tf.train.Feature(float_list=tf.train.FloatList(value=x)),
                "y": tf.train.Feature(float_list=tf.train.FloatList(value=[y]))}))
            w.write(ex.SerializeToString())

spec = {"x": tf.io.FixedLenFeature([8], tf.float32),
        "y": tf.io.FixedLenFeature([1], tf.float32)}
ds = (tf.data.Dataset.list_files(str(out / "*.tfrecord"), seed=42)
      .interleave(tf.data.TFRecordDataset, num_parallel_calls=tf.data.AUTOTUNE)
      .batch(4096)
      .map(lambda r: tf.io.parse_example(r, spec), num_parallel_calls=tf.data.AUTOTUNE)
      .prefetch(tf.data.AUTOTUNE))
rows = sum(int(b["x"].shape[0]) for b in ds)
print(f"TFRecord shards: {len(list(out.glob('*.tfrecord')))} | streamed {rows:,} rows")
print("Batch:", next(iter(ds))["x"].shape)
