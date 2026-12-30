import httpx
from rp_mlops import load_gold

X, _ = load_gold("test")
url = "http://localhost:8501/v1/models/churn_keras"

print("model status:", httpx.get(url).json()["model_version_status"][0]["state"])
resp = httpx.post(url + ":predict", json={"instances": X[:3].tolist()})
print("TF Serving predictions:", [round(p[0], 3) for p in resp.json()["predictions"]])
