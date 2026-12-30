import mlflow
from rp_mlops import MLFLOW_URI, load_gold, stats, torch_model, train_torch

mlflow.set_tracking_uri(MLFLOW_URI)          # where runs are stored
mlflow.set_experiment("retailpulse-churn")   # one experiment, many runs
X, y = load_gold("train")
Xv, yv = load_gold("val")

for hidden in [32, 64, 128]:                 # a small hyper-parameter sweep
    with mlflow.start_run(run_name=f"torch-mlp-{hidden}"):
        mlflow.set_tags({"framework": "pytorch", "data": "gold.customer_features"})
        mlflow.log_params({"hidden": hidden, "lr": 1e-3, "epochs": 6, "seed": 42})

        def log_epoch(epoch, loss, auc):
            mlflow.log_metrics({"train_loss": loss, "val_auc": auc}, step=epoch)

        model, auc = train_torch(torch_model(*stats(X), hidden), X, y, Xv, yv,
                                 on_epoch=log_epoch)
        mlflow.pytorch.log_model(model, name="model", input_example=Xv[:3])
        print(f"torch-mlp-{hidden:<4} val_auc={auc:.4f}  -> logged to MLflow")
