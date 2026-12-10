import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, device_map="auto")
print("LOADED", model.hf_device_map if hasattr(model, "hf_device_map") else "", flush=True)
msgs = [[{"role": "user", "content": "Обчисли: 339 + 612. Розв'яжи крок за кроком і закінчи рядком Відповідь: <число>"}]] * 32
texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
t = time.time()
out = model.generate(**enc, max_new_tokens=200, do_sample=False)
dt = time.time() - t
gen = out[:, enc["input_ids"].shape[1]:]
print("GEN", round(dt, 1), gen.numel(), round(gen.numel() / dt), repr(tok.decode(gen[0], skip_special_tokens=True)[:300]))
print("SMOKE6 DONE")
