import re
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import rp_pipeline as rp

# 1) Tools: ordinary Python functions over our Gold data and Episode 7 model
gold = rp.load_gold().set_index("customer_id")
model = rp.churn_mlp_torch()
model.load_state_dict(torch.load("models/churn_mlp_torch.pt"))
mu, sd = gold[rp.FEATURES].mean(), gold[rp.FEATURES].std()
reviews = pd.read_json("data/bronze/reviews.json", lines=True)

def churn_risk(c):
    x = torch.tensor(((gold.loc[c, rp.FEATURES] - mu) / sd).to_numpy("float32"))
    return f"churn risk {torch.sigmoid(model(x)).item():.0%}"

def order_history(c):
    r = gold.loc[c]
    return f"{r.frequency_90d:.0f} orders, ${r.monetary_90d:,.0f} in last 90 days, last order {r.recency_days:.0f} days ago"

def review_mood(c):
    r = reviews[reviews.customer_id == c].rating
    return f"{len(r)} reviews, average {r.mean():.1f} stars" if len(r) else "no reviews"

TOOLS = {"churn_risk": churn_risk, "order_history": order_history, "review_mood": review_mood}

# 2) Brain: a small language model picks the next action from an allow-list
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").eval()

def choose(question, notes, options):
    chat = [{"role": "system", "content": "You are RetailPulse's retention agent. Tools: churn_risk (probability "
             "the customer stops buying), order_history (recent orders and spend), review_mood (star ratings), "
             "final_answer (stop when you know enough). Reply with one tool name."},
            {"role": "user", "content": f"Question: {question}\nFindings so far: {notes or 'none'}\nNext tool?"}]
    prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    def logprob(opt):
        ids = tok(prompt + opt, return_tensors="pt").input_ids
        n = len(tok(opt).input_ids)
        with torch.no_grad():
            lp = lm(ids).logits[0, -n - 1:-1].log_softmax(-1)
        return lp.gather(1, ids[0, -n:, None]).sum().item()
    return max(options, key=logprob)

# 3) Loop: plan -> act -> observe, with guardrails
def run_agent(question, max_steps=4):
    cid = int(re.search(r"\d+", question).group())            # guardrail: id must exist
    assert cid in gold.index, "unknown customer"
    notes = []
    print(f"USER  {question}")
    for step in range(1, max_steps + 1):
        options = [t for t in TOOLS if t not in " ".join(notes)] + ["final_answer"]
        action = choose(question, "; ".join(notes), options)
        if action == "final_answer":
            break
        result = TOOLS[action](cid)
        notes.append(f"{action}: {result}")
        print(f"STEP {step}  {action:<14} -> {result}")
    risk = float(re.search(r"risk (\d+)%", " ".join(notes)).group(1)) if "risk" in " ".join(notes) else 0
    plan = "offer a 10% retention coupon" if risk >= 30 else "no offer needed"
    print(f"AGENT {plan}  [needs human approval before sending]")

run_agent("Should we send customer 72660 a retention offer?")
