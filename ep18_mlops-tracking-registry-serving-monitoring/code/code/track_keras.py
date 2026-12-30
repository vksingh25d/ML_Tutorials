import keras
import mlflow
from sklearn.metrics import roc_auc_score
from rp_mlops import MLFLOW_URI, load_gold, keras_model

mlflow.set_tracking_uri(MLFLOW_URI)
mlflow.set_experiment("retailpulse-churn")   # same experiment as PyTorch
X, y = load_gold("train")
Xv, yv = load_gold("val")

for hidden in [64, 128]:
    with mlflow.start_run(run_name=f"keras-mlp-{hidden}"):
        mlflow.set_tags({"framework": "tensorflow", "data": "gold.customer_features"})
        mlflow.log_params({"hidden": hidden, "lr": 1e-3, "epochs": 6, "seed": 42})
        model = keras_model(X, hidden)
        model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy")
        model.fit(X, y, validation_data=(Xv, yv), epochs=6, batch_size=512,
                  verbose=0, callbacks=[mlflow.keras.MlflowCallback()])
        auc = roc_auc_score(yv, model.predict(Xv, verbose=0).ravel())
        mlflow.log_metric("val_auc", auc)
        mlflow.keras.log_model(model, name="model")
        print(f"keras-mlp-{hidden:<4} val_auc={auc:.4f}  -> logged to MLflow")
