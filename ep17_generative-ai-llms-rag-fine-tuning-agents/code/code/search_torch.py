import torch
from rp_genai import embed, knowledge_base

kb, emb = knowledge_base()
E = torch.from_numpy(emb)                 # (5008, 384)

def search(query, k=3):
    q = torch.from_numpy(embed([query]))  # (1, 384)
    scores = (q @ E.T)[0]                 # cosine similarity
    top = torch.topk(scores, k).indices.numpy()
    return kb.iloc[top].assign(score=scores[top].numpy())

hits = search("waterproof shoes for running in the rain")
for h in hits.itertuples():
    print(f"{h.score:.3f}  {h.text[:78]}...")
