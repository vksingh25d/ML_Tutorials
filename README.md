# Machine Learning From Scratch: PyTorch & TensorFlow (all 20 episodes)

One connected course: RetailPulse, a retailer with ~2.1 PB of data, taken from raw Bronze data to clean Silver, Gold features, PyTorch and TensorFlow models, and predictions on new structured and unstructured data.

## Episodes

| # | Episode | Length | Folder |
|---|---|---|---|
| 1 | The Business Case, From Petabytes to Predictions | 10:09 | `ep01_business-case-petabytes-to-predictions/` |
| 2 | Tensors, Autograd & Gradient Descent Explained | 13:55 | `ep02_tensors-autograd-gradient-descent/` |
| 3 | Bronze Layer: Ingest Petabyte-Scale Data with PySpark & Delta Lake | 15:45 | `ep03_bronze-layer-ingest-petabytes-pyspark/` |
| 4 | Data Cleansing & Data Quality at Scale with PySpark: The Silver Layer | 16:16 | `ep04_silver-data-cleansing-data-quality/` |
| 5 | Feature Engineering & Data Leakage Explained: Gold Layer with PySpark | 16:15 | `ep05_gold-feature-engineering-leakage-safe-splits/` |
| 6 | Classical ML Baseline: scikit-learn & XGBoost for Churn | 15:54 | `ep06_classical-ml-baseline-sklearn-xgboost/` |
| 7 | Your First Neural Network in PyTorch: Training Loop, Early Stopping & Churn Prediction | 15:58 | `ep07_first-neural-network-pytorch/` |
| 8 | PyTorch vs TensorFlow Keras: The Same Neural Network, Side by Side | 13:46 | `ep08_same-network-tensorflow-keras/` |
| 9 | Training at Scale: GPUs, Mixed Precision, DDP, FSDP & tf.distribute | 14:43 | `ep09_training-at-scale-gpus-mixed-precision-distributed/` |
| 10 | Hyperparameter Tuning, Regularisation & Explainable AI (Optuna, KerasTuner, SHAP) | 16:32 | `ep10_tuning-regularisation-explainable-ai/` |
| 11 | Time-Series Demand Forecasting with LSTM, TCN & Transformers | 18:23 | `ep11_time-series-demand-forecasting/` |
| 12 | NLP & Transformers From Scratch: Sentiment, Embeddings, NER on Real Reviews | 14:23 | `ep12_unstructured-text-nlp-transformers/` |
| 13 | Computer Vision From Scratch: CNNs, Transfer Learning & Vision Transformers | 21:13 | `ep13_images-cnns-transfer-learning-vision-transformers/` |
| 14 | Unsupervised & Self-Supervised Learning: K-Means, Autoencoders, Contrastive | 15:27 | `ep14_unsupervised-self-supervised-learning/` |
| 15 | Recommendation Systems with Embeddings: Two-Tower Models in PyTorch & TensorFlow | 19:16 | `ep15_recommendation-systems-with-embeddings/` |
| 16 | Reinforcement Learning for Dynamic Pricing: Bandits, MDPs & PPO in PyTorch + TensorFlow | 14:54 | `ep16_reinforcement-learning-dynamic-pricing/` |
| 17 | Generative AI From Scratch: LLMs, RAG, LoRA Fine-Tuning & AI Agents | 19:41 | `ep17_generative-ai-llms-rag-fine-tuning-agents/` |
| 18 | MLOps From Scratch: MLflow, ONNX, FastAPI, Docker, TorchServe & Drift Monitoring | 15:22 | `ep18_mlops-tracking-registry-serving-monitoring/` |
| 19 | Predicting on New Data: Build an ML Prediction App with PyTorch, TensorFlow, FastAPI & Streamlit | 15:21 | `ep19_predicting-on-new-data-retailpulse-predict-app/` |
| 20 | Latest ML Trends & Your Roadmap: torch.compile, Keras 3, JAX, SLMs, AI Agents | 15:55 | `ep20_capstone-latest-ml-trends-roadmap/` |

Total running time: 5 h 19 min.

## What is in each episode folder

- `epNN_<topic>.mp4`: the full episode, 1920x1080, male narration. Opens with the round-photo title card, then Overview and Purpose, and ends with like / subscribe / bell. No Watch Next or Recommended sections.
- `epNN_thumbnail.png`: YouTube thumbnail, 1280x720, round host photo.
- `epNN_short.mp4`: vertical 1080x1920 YouTube Short teaser.
- `youtube_kit/`: `epNN_youtube.md` (title, description with chapters, tags, settings, pinned comment, LinkedIn and X posts), `epNN_youtube.json` (same data, machine-readable) and `epNN_captions.srt` (English subtitles).
- `code/`: the episode's runnable Python code (`code/`), the real outputs shown on screen (`outputs/`), charts and the `episode.yaml` spec.

There is no GitHub repository for the series, so each description's CODE line points to that episode's `code/` folder in this download. If you publish the code later, replace that line with the link.

## Uploading an episode to YouTube

1. Upload `epNN_<topic>.mp4` and paste the title, description and tags from `youtube_kit/epNN_youtube.md`.
2. Set the thumbnail to `epNN_thumbnail.png` and add `youtube_kit/epNN_captions.srt` as English subtitles.
3. Category Education, not made for kids, add to the playlist "Machine Learning From Scratch: PyTorch & TensorFlow (Full Course)".
4. Upload `epNN_short.mp4` as a Short and pin the comment from the kit.

## Other files

- `SERIES_PLAN.md`: the business case, data contracts and how the 20 episodes connect.
- `shared/ml_from_scratch_template.zip`: the renderer and episode template used to make every video.
- `shared/lifecycle.py`: the end-to-end RetailPulse lifecycle script.
