import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

chat = pd.read_parquet("data/silver/chats.parquet").sample(5000, random_state=42)
emb = SentenceTransformer("all-MiniLM-L6-v2").encode(chat.text.tolist(), batch_size=128)

chat["topic"] = KMeans(n_clusters=6, n_init=10, random_state=42).fit_predict(emb)

# name each topic by its most distinctive words (class-based TF-IDF)
docs = chat.groupby("topic").text.apply(" ".join)
vec = TfidfVectorizer(stop_words="english", token_pattern=r"[a-z]{4,}")
scores = vec.fit_transform(docs).toarray()
words = vec.get_feature_names_out()
for t, row in zip(docs.index, scores):
    print(f"topic {t}  {(chat.topic == t).sum():5,} chats  ", ", ".join(words[row.argsort()[-4:][::-1]]))

purity = chat.groupby("topic").intent.agg(lambda s: s.value_counts().iloc[0]).sum() / len(chat)
print(f"match with true intents (purity): {purity:.2f}")
chat.to_parquet("data/silver/chat_topics.parquet")
