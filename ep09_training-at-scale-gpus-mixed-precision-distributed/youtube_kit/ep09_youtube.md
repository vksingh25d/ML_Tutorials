# YouTube upload kit: Episode 09

**Title:** Training at Scale: GPUs, Mixed Precision, DDP, FSDP & tf.distribute | PyTorch & TensorFlow Ep 9

**Description:**

```
Your model trains on a laptop, but your business has 180 million customers. In episode 9 we take the RetailPulse churn model from Episodes 7 and 8 and scale it: device selection, float16 vs bfloat16, mixed precision (torch.autocast and Keras mixed_bfloat16), torch.compile and XLA, PyTorch DDP and FSDP, TensorFlow MirroredStrategy, a Spark to Parquet/TFRecord/WebDataset streaming handoff, and checkpoint/resume after a crash. All code is real and runs on a CPU, and the same code scales to GPU clusters.

Episode 9 of 20 in "Machine Learning From Scratch: PyTorch & TensorFlow (Full Course)".

IN THIS EPISODE
- Pick the right device and number format
- Speed up the math
- Train on many devices
- Feed the model and never lose a run

WHY IT MATTERS
- Real data does not fit on one laptop
- Training time is money
- You leave with one scalable training recipe

CHAPTERS
0:00 Intro
0:24 Overview & Purpose
1:21 Why scale
2:20 Devices
3:00 Precision
3:47 AMP, compile and XLA
5:42 DDP
7:50 FSDP
8:34 tf.distribute
9:43 Spark handoff
10:30 Streaming loaders
12:06 Checkpointing
13:09 The recipe
13:39 Recap
14:18 Like & Subscribe

CODE: Full runnable code for this episode is on GitHub: https://github.com/vksingh25d/ML_Tutorials/tree/main/ep09_training-at-scale-gpus-mixed-precision-distributed/code
PLAYLIST: Machine Learning From Scratch: PyTorch & TensorFlow (Full Course)

If this helped, like, subscribe and turn on the bell. Questions? Drop them in the comments.

#MachineLearning #PyTorch #TensorFlow #DistributedTraining #GPU #MLOps
```

**Tags:** pytorch distributed training, pytorch ddp tutorial, fsdp pytorch, tf.distribute, mirroredstrategy, mixed precision training, bfloat16, torch.compile, xla tensorflow, gpu training, webdataset, tfrecord, spark to pytorch, checkpointing pytorch, machine learning course, pytorch tutorial, tensorflow tutorial, ml for beginners, machine learning, pytorch, tensorflow, python, deep learning, machine learning for beginners, ml from scratch, keras, data science

**Settings:** Category Education · Not made for kids · Language English · Upload `captions.srt` as English subtitles · Thumbnail `thumbnail.png` · Add to playlist above · End screen: subscribe element only.

**Pinned comment:**

Episode 9 of 20 is live! What hardware do you train on: laptop CPU, a single GPU, or a cluster? Tell me below, and share your own benchmark numbers. All code is linked in the description.

**Promotion**

- LinkedIn: Episode 9 of Machine Learning From Scratch is live: Training at Scale. We take one churn model from a laptop to a distributed recipe with mixed precision (bf16), torch.compile, XLA, PyTorch DDP and FSDP, TensorFlow MirroredStrategy, Spark-to-PyTorch/TF streaming shards and crash-safe checkpoints, all with real runnable code and honest benchmarks. #MachineLearning #PyTorch #TensorFlow
- X / Twitter: Ep 9 of ML From Scratch is live 🚀 Training at Scale: bf16 vs fp16, AMP, torch.compile, XLA, DDP, FSDP, tf.distribute, Spark→WebDataset shards, checkpoints. Real code, honest benchmarks. #PyTorch #TensorFlow #MachineLearning
- Community post: Episode 9 is live: Training at Scale! We measured mixed precision, torch.compile and XLA on a plain CPU, and the results surprised us. Did you expect them? Vote and comment below.
- Shorts teaser: `short.mp4` (vertical 1080x1920), post the same day with the episode link in the comment.

Runtime: 14:43