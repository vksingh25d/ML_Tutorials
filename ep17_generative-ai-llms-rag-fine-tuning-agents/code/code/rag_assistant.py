import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rp_genai import embed, knowledge_base

kb, emb = knowledge_base()
name = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)

SYSTEM = ("You are the RetailPulse shopping assistant. Answer ONLY from the "
          "sources. Cite sources like [1]. If the sources do not contain the "
          "answer, say: I don't know.")

def retrieve(question, k=4):                      # R: find evidence
    scores = emb @ embed([question])[0]
    return kb.iloc[scores.argsort()[::-1][:k]]

def generate(messages, max_new_tokens=120, **kw):  # G: write the answer
    x = tok.apply_chat_template(messages, add_generation_prompt=True,
                                return_tensors="pt", return_dict=True, **kw)
    out = llm.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def ask(question):                                 # A: augment the prompt
    docs = retrieve(question)
    context = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(docs.text))
    prompt = f"Sources:\n{context}\n\nQuestion: {question}\nCite sources like [1]."
    answer = generate([{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": prompt}])
    return answer, docs.doc_id.tolist()

if __name__ == "__main__":
    torch.manual_seed(42)
    for q in ["What is the return window for electronics?",
              "What is the cheapest waterproof hiking backpack?",
              "Do you sell electric scooters?"]:
        answer, sources = ask(q)
        print(f"Q: {q}\nA: {answer}\nSources: {sources}\n")
