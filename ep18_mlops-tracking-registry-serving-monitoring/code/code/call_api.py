import time
import httpx
from rp_mlops import FEATURES, prod_batch

new = prod_batch().head(3)                       # brand-new customers, never seen in training
payload = [{"customer_id": int(r.customer_id), **{f: float(r[f]) for f in FEATURES}}
           for _, r in new.iterrows()]

print("GET  /health ->", httpx.get("http://localhost:8000/health").json())
t0 = time.perf_counter()
resp = httpx.post("http://localhost:8000/predict", json=payload)
print(f"POST /predict -> {resp.status_code} in {(time.perf_counter() - t0) * 1e3:.0f} ms")
for row in resp.json():
    print("  ", row)

bad = dict(payload[0], return_rate=7.5)          # invalid input is rejected, not scored
print("bad input     ->", httpx.post("http://localhost:8000/predict", json=[bad]).status_code)
