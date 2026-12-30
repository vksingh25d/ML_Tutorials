import tensorflow as tf
from rp_genai import embed, knowledge_base

kb, emb = knowledge_base()
E = tf.constant(emb)                      # (5008, 384)

def search(query, k=3):
    q = tf.constant(embed([query]))       # (1, 384)
    scores = tf.matmul(q, E, transpose_b=True)[0]
    top = tf.math.top_k(scores, k).indices.numpy()
    return kb.iloc[top].assign(score=scores.numpy()[top])

hits = search("waterproof shoes for running in the rain")
for h in hits.itertuples():
    print(f"{h.score:.3f}  {h.text[:78]}...")
