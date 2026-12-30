import keras
import numpy as np

model = keras.models.load_model("models/churn_mlp_keras.keras")

# Three brand-new customers, raw values (no scaling needed)
new = np.array([
    # recency freq90 money90 basket return sess30 tenure sentiment
    [   3,    4,   310.0,  77.5,  0.00,   2,  1500,  0.8],  # loyal
    [  60,    1,    25.0,  25.0,  0.00,   0,   400,  0.0],  # cooling
    [ 400,    0,     0.0,  18.0,  0.10,   0,   900, -0.6],  # gone quiet
], dtype="float32")

probs = model.predict(new, verbose=0).ravel()
for name, p in zip(["loyal", "cooling", "gone quiet"], probs):
    flag = "AT RISK" if p >= 0.40 else "ok"  # above avg churn
    print(f"{name:<11} churn prob {p:.2f}  {flag}")
