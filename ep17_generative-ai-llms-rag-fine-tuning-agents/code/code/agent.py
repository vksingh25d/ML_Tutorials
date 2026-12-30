import json
import re
from rag_assistant import generate
from shopping_tools import TOOLS

SYSTEM = ("You are the RetailPulse shopping agent. Use the tools to get facts. "
          "Never invent products, prices or policies. Answer in at most 5 short lines.")

def run_agent(question, max_steps=4):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for step in range(max_steps):
        reply = generate(msgs, max_new_tokens=300, tools=list(TOOLS.values()))
        calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", reply, re.S)
        if not calls:                                   # no tool needed: final answer
            return reply
        msgs.append({"role": "assistant", "content": reply})
        for c in map(json.loads, calls):                # act, then observe
            result = TOOLS[c["name"]](**c["arguments"])
            print(f"step {step + 1}: {c['name']}({c['arguments']})")
            msgs.append({"role": "tool", "content": result})
    return "Sorry, I could not finish that."

print("ANSWER:", run_agent("I need waterproof trail running shoes under $20. "
                           "What do you have, and can I return them if they don't fit?"))
