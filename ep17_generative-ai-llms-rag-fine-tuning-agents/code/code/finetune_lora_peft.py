import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from pitch_data import pitch_examples

torch.manual_seed(42)
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
train, test = pitch_examples()

def chat(prompt, answer=None):
    msgs = [{"role": "user", "content": prompt}] + ([{"role": "assistant", "content": answer}] if answer else [])
    return tok.apply_chat_template(msgs, add_generation_prompt=answer is None, tokenize=False)

def card(prompt):
    x = tok(chat(prompt), return_tensors="pt")
    out = model.generate(**x, max_new_tokens=48, do_sample=False)
    return tok.decode(out[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip()

print("BEFORE:", card(test[0][0])[:150].replace("\n", " / "))

config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
model = get_peft_model(model, config)
model.print_trainable_parameters()

opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
model.train()
for epoch in range(2):
    for i in range(0, len(train), 8):
        batch = tok([chat(p, a) for p, a in train[i:i + 8]], return_tensors="pt", padding=True)
        labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
        loss = model(**batch, labels=labels).loss
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {epoch + 1}  loss {loss.item():.3f}")

model.eval()
print("AFTER: ", card(test[0][0]).replace("\n", " / "))
print("TARGET:", test[0][1].replace("\n", " / "))
model.save_pretrained("models/assistant_lora_torch")    # adapter only, a few MB
