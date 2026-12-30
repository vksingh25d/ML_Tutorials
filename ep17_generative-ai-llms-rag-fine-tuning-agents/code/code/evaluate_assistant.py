import numpy as np
import pandas as pd
from rag_assistant import ask, retrieve

# Golden set: question -> document that holds the answer -> fact the answer must contain
gold = pd.DataFrame([
    ("How many days do I have to return a laptop?", "policy-0", "15"),
    ("Can I return opened lipstick?", "policy-0", "damaged"),
    ("My blender arrived broken, what do I do?", "policy-1", "7 days"),
    ("How much is express delivery?", "policy-2", "12.99"),
    ("When is standard shipping free?", "policy-2", "35"),
    ("How many points do Gold members earn per dollar?", "policy-3", "3"),
    ("A rival store is cheaper, will you match it?", "policy-4", "14"),
    ("How long is the warranty on headphones?", "policy-5", "1-year"),
    ("How long will you hold my store pickup order?", "policy-6", "5 days"),
    ("Will the assistant tell me another customer's phone number?", "policy-7", "never"),
], columns=["question", "doc_id", "fact"])

# 1) Retrieval: is the right document in the top k?  (Recall@k, MRR)
ranks = []
for q, d in zip(gold.question, gold.doc_id):
    ids = retrieve(q, k=10).doc_id.tolist()
    ranks.append(ids.index(d) + 1 if d in ids else np.inf)
ranks = np.array(ranks)
print(f"Recall@1 {np.mean(ranks <= 1):.0%} | Recall@4 {np.mean(ranks <= 4):.0%} | MRR {np.mean(1 / ranks):.2f}")

# 2) Generation: grounded (has the fact) and cited
rows = []
for q, fact in zip(gold.question, gold.fact):
    answer, _ = ask(q)
    rows.append({"fact": fact.lower() in answer.lower(), "cited": "[" in answer})
res = pd.DataFrame(rows)
print(f"Answer correctness {res.fact.mean():.0%} | Citation rate {res.cited.mean():.0%}")
for q, a in zip(gold.question[:2], [ask(q)[0] for q in gold.question[:2]]):
    print(f"  {q} -> {a[:80]}")
