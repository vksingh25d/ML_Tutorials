import mlflow
import torch
from mlflow import MlflowClient
from rp_mlops import MLFLOW_URI, load_gold

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

for framework, name in [("pytorch", "churn_mlp_torch"), ("tensorflow", "churn_mlp_keras")]:
    best = mlflow.search_runs(experiment_names=["retailpulse-churn"],
                              filter_string=f"tags.framework = '{framework}'",
                              order_by=["metrics.val_auc DESC"], max_results=1).iloc[0]
    mv = mlflow.register_model(f"runs:/{best.run_id}/model", name)   # new version
    client.set_registered_model_alias(name, "champion", mv.version)  # movable label
    client.set_model_version_tag(name, mv.version, "gold_snapshot", "2023-07-08")
    print(f"{name:<16} v{mv.version} @champion  val_auc={best['metrics.val_auc']:.4f}")

# Anyone can now load "the champion" without knowing run ids or file paths
model = mlflow.pytorch.load_model("models:/churn_mlp_torch@champion")
X, _ = load_gold("test")
print("\nchurn probability, 3 test customers:", model(torch.tensor(X[:3])).detach().numpy().round(3))
