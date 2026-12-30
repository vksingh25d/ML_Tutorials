import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.manual_seed(42)

df = pd.read_parquet("data/gold/review_text.parquet").sample(8000, random_state=42)
train, test = df[:6000], df[6000:]
new = pd.read_csv("new_reviews.csv")

name = "distilbert-base-uncased"  # pre-trained, 66M parameters
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
opt = torch.optim.AdamW(model.parameters(), lr=5e-5)

def enc(texts):
    return tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt")

model.train()
for i in range(0, len(train), 32):                      # 1 epoch, batch 32
    b = train[i:i + 32]
    loss = model(**enc(b.text), labels=torch.tensor(b.label.values)).loss
    loss.backward(); opt.step(); opt.zero_grad()
    if i % 1600 == 0: print(f"step {i // 32:3d}  loss {loss.item():.3f}")

model.eval()
@torch.no_grad()
def predict(texts):
    return torch.cat([model(**enc(texts[j:j + 64])).logits.argmax(-1) for j in range(0, len(texts), 64)])

acc = (predict(test.text.tolist()) == torch.tensor(test.label.values)).float().mean().item()
new_acc = (predict(new.text.tolist()) == torch.tensor(new.label.values)).float().mean().item()
print(f"test accuracy {acc:.3f}   new-phrasing accuracy {new_acc:.3f}")
model.save_pretrained("models/review_sentiment_pt"); tok.save_pretrained("models/review_sentiment_pt")
json.dump({"acc": acc, "new_acc": new_acc}, open("data/m_pt.json", "w"))
