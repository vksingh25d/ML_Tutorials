from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim
query = "the parcel came broken"
docs = ["The lamp arrived damaged",
        "Box was crushed and the kettle is cracked",
        "Love this jacket, looks great",
        "Took three weeks to arrive"]

q, d = model.encode(query), model.encode(docs)
print("vector size:", q.shape[0], " first values:", q[:4].round(3))
for doc, s in zip(docs, util.cos_sim(q, d)[0]):
    print(f"{s:.2f}  {doc}")
