from functools import lru_cache

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "Qwen/Qwen2.5-0.5B-Instruct"        # a small language model (SLM)
tok = AutoTokenizer.from_pretrained(NAME)
lm = AutoModelForCausalLM.from_pretrained(NAME).eval()
print(f"{NAME.split('/')[1]}  {sum(p.numel() for p in lm.parameters()) / 1e6:.0f}M params, laptop CPU")
POS, NEG = tok.encode("Positive")[0], tok.encode("Negative")[0]

@lru_cache(maxsize=None)
def sentiment(review):                         # zero-shot: no RetailPulse training at all
    chat = [{"role": "user", "content": "Is this product review Positive or Negative? "
             f"Answer with one word.\nReview: {review}"}]
    text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    with torch.no_grad():
        logits = lm(**tok(text, return_tensors="pt")).logits[0, -1]
    return "positive" if logits[POS] > logits[NEG] else "negative"

reviews = pd.read_json("data/bronze/reviews.json", lines=True).sample(300, random_state=42)
truth = (reviews.rating >= 4).map({True: "positive", False: "negative"})
pred = reviews.text.map(sentiment)
print(f"Zero-shot accuracy on 300 RetailPulse reviews: {(pred == truth).mean():.1%}")
for new in ["Battery died in two days, want a refund",
            "Gift arrived early and my daughter loves it",
            "Box was crushed but the support team fixed it fast"]:
    print(f"  {sentiment(new):<8} <- {new}")
