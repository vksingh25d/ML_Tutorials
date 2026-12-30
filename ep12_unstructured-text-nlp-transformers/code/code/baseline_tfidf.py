import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_parquet("data/gold/review_text.parquet").sample(8000, random_state=42)
train, test = df[:6000], df[6000:]
new = pd.read_csv("new_reviews.csv")  # phrasing never seen in training

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
clf = LogisticRegression(max_iter=1000).fit(vec.fit_transform(train.text), train.label)

pred = clf.predict(vec.transform(test.text))
acc, f1 = accuracy_score(test.label, pred), f1_score(test.label, pred, average="macro")
new_acc = accuracy_score(new.label, clf.predict(vec.transform(new.text)))
print(f"vocabulary: {len(vec.vocabulary_):,} n-grams")
print(f"test accuracy {acc:.3f}   macro-F1 {f1:.3f}")
print(f"new-phrasing accuracy {new_acc:.3f}")
json.dump({"acc": acc, "f1": f1, "new_acc": new_acc}, open("data/m_tfidf.json", "w"))
