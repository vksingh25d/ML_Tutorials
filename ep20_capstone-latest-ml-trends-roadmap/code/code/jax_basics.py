import jax
import jax.numpy as jnp
from sklearn.metrics import roc_auc_score
import rp_pipeline as rp

xtr, ytr, xte, yte = rp.split(rp.load_gold())
key = jax.random.PRNGKey(42)
params = {"w": jax.random.normal(key, (xtr.shape[1],)) * 0.01, "b": jnp.array(0.0)}

def predict(p, x):                      # pure function, no hidden state
    return jax.nn.sigmoid(x @ p["w"] + p["b"])

def loss(p, x, y):
    pr = jnp.clip(predict(p, x), 1e-7, 1 - 1e-7)
    return -jnp.mean(y * jnp.log(pr) + (1 - y) * jnp.log(1 - pr))

@jax.jit                                # compile the whole step with XLA
def step(p, x, y, lr=0.5):
    grads = jax.grad(loss)(p, x, y)     # automatic differentiation
    return jax.tree.map(lambda a, g: a - lr * g, p, grads)

for i in range(101):
    params = step(params, xtr, ytr)
    if i % 25 == 0:
        print(f"step {i:3d}  loss {loss(params, xtr, ytr):.4f}")

score_one = jax.vmap(lambda row: predict(params, row))   # 1 row -> batch
print(f"JAX logistic regression  test ROC-AUC {roc_auc_score(yte, score_one(xte)):.3f}")
