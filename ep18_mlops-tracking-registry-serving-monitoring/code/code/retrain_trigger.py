import json
import mlflow
import torch
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from rp_mlops import DATA, FEATURES, MLFLOW_URI, TARGET, prod_batch, stats, torch_model, train_torch

report = json.load(open(DATA / "drift_report.json"))
rules = {"feature PSI > 0.2": max(report["psi"].values()) > 0.2,
         "AUC drop > 0.03": report["auc_ref"] - report["auc_new"] > 0.03}
print("triggers:", rules)
if not any(rules.values()):
    raise SystemExit("no trigger fired -> keep the champion")

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("retailpulse-churn")
new = prod_batch().sample(frac=1, random_state=42)          # fresh labelled quarter
cut = int(len(new) * 0.7)                                   # 70% to fit, 30% to judge
fit, hold = new.iloc[:cut], new.iloc[cut:]
X, y = fit[FEATURES].to_numpy("float32"), fit[TARGET].to_numpy("float32")
Xh, yh = hold[FEATURES].to_numpy("float32"), hold[TARGET].to_numpy("float32")

with mlflow.start_run(run_name="torch-mlp-retrain") as run:
    mlflow.set_tags({"framework": "pytorch", "trigger": "drift"})
    challenger, _ = train_torch(torch_model(*stats(X), 64), X, y, Xh, yh)
    mlflow.pytorch.log_model(challenger, name="model", input_example=Xh[:3])
champion = mlflow.pytorch.load_model("models:/churn_mlp_torch@champion")
with torch.no_grad():
    auc = {name: roc_auc_score(yh, m(torch.tensor(Xh)).detach().numpy())
           for name, m in [("champion", champion), ("challenger", challenger)]}
print({k: round(v, 4) for k, v in auc.items()})

client = MlflowClient()
if auc["challenger"] > auc["champion"] + 0.005:             # promotion gate
    old = client.get_model_version_by_alias("churn_mlp_torch", "champion").version
    mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", "churn_mlp_torch")
    client.set_registered_model_alias("churn_mlp_torch", "previous", old)  # 1-click rollback
    client.set_registered_model_alias("churn_mlp_torch", "champion", mv.version)
    print(f"PROMOTED: v{mv.version} is @champion, v{old} kept as @previous")
else:
    print("challenger not better -> champion stays")
