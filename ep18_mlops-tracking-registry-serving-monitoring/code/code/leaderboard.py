import mlflow
from rp_mlops import MLFLOW_URI

mlflow.set_tracking_uri(MLFLOW_URI)
runs = mlflow.search_runs(experiment_names=["retailpulse-churn"],
                          order_by=["metrics.val_auc DESC"])
cols = {"tags.mlflow.runName": "run", "tags.framework": "framework",
        "params.hidden": "hidden", "metrics.val_auc": "val_auc"}
board = runs[list(cols)].rename(columns=cols).round(4)
print(f"{len(board)} runs in experiment 'retailpulse-churn'\n")
print(board.to_string(index=False))
print("\nbest run:", board.iloc[0].run, "| run_id", runs.iloc[0].run_id[:8])
