import json
import keras, shap, torch
from churn_data import FEATURES, load_splits
from train_torch import predict_proba

(Xtr, _), _, (Xte, _) = load_splits()
tm = torch.load("models/churn_mlp_torch.pt", weights_only=False)
km = keras.saving.load_model("models/churn_mlp_keras.keras")
models = {
    "PyTorch": lambda X: predict_proba(tm, X),
    "Keras": lambda X: km.predict(X, batch_size=8192,
                                  verbose=0).ravel(),
}
background = shap.sample(Xtr, 100, random_state=42)
customers = Xte[:300]  # 300 unseen test customers

importance, values = {}, {}
for name, f in models.items():
    explainer = shap.Explainer(f, background,
                               feature_names=FEATURES)
    sv = explainer(customers)          # one value per feature
    importance[name] = abs(sv.values).mean(0)
    values[name] = sv.values.tolist()
    gap = abs(sv.base_values + sv.values.sum(1) - f(customers))
    print(f"{name}: {type(explainer).__name__}, "
          f"additivity error {gap.max():.1e}")

print(f"\n{'feature':17s} PyTorch  Keras   (mean |SHAP|)")
order = importance["PyTorch"].argsort()[::-1]
for i in order:
    print(f"{FEATURES[i]:17s} {importance['PyTorch'][i]:.4f}"
          f"   {importance['Keras'][i]:.4f}")
json.dump({"values": values, "x": customers.tolist()},
          open("results/shap.json", "w"))
