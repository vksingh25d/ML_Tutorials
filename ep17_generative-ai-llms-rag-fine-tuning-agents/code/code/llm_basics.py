import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(42)
name = "Qwen/Qwen2.5-1.5B-Instruct"             # open-weights LLM, Apache-2.0
tok = AutoTokenizer.from_pretrained(name)
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
print("Parameters:", f"{llm.num_parameters() / 1e9:.2f} billion")

# 1) An LLM reads tokens, not words
ids = tok("RetailPulse ships espresso machines", return_tensors="pt").input_ids
print("Tokens:", tok.convert_ids_to_tokens(ids[0]))

# 2) It predicts the next token: a probability for every token in its vocabulary
with torch.no_grad():
    probs = llm(ids).logits[0, -1].float().softmax(-1)
top = probs.topk(5)
print("Next token:", [(tok.decode(int(i)), round(float(p), 3)) for p, i in zip(*top)])

# 3) Ask about OUR store with no context: it can only guess
msgs = [{"role": "user", "content": "What is RetailPulse's return window for electronics? One sentence."}]
x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = llm.generate(**x, max_new_tokens=40, do_sample=False)
print("LLM alone:", tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
