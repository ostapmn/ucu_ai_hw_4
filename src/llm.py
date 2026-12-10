import json
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import kagglehub
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "gemma": "google/gemma-3/transformers/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
BATCH = 24


def path_of(name):
    ref = MODELS.get(name, name)
    return kagglehub.model_download(ref) if ref.startswith("google/") else ref


def load_model(name):
    path = path_of(name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, device_map="auto", max_memory={0: "6GiB", 1: "10GiB"})
    return tok, model


def chat_text(tok, content):
    msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(tok, model, contents, max_new, batch=BATCH, stop=None, ckpt=None):
    texts = [chat_text(tok, c) for c in contents]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    if ckpt and os.path.exists(ckpt):
        saved = json.load(open(ckpt))
        if len(saved) == len(outs):
            outs = saved
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        if all(outs[i] is not None for i in idx):
            continue
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, stop_strings=stop, tokenizer=tok if stop else None)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, d in zip(idx, dec):
            outs[i] = d
        print("PROGRESS", start + len(idx), len(texts), flush=True)
        if ckpt:
            json.dump(outs, open(ckpt, "w"), ensure_ascii=False)
    return outs


def sample(tok, model, contents, max_new, n, batch=BATCH, temp=0.7, ckpt=None):
    texts = [chat_text(tok, c) for c in contents]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    if ckpt and os.path.exists(ckpt):
        saved = json.load(open(ckpt))
        if len(saved) == len(outs):
            outs = saved
    torch.manual_seed(42)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        if all(outs[i] is not None for i in idx):
            continue
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.95, top_k=0, num_return_sequences=n)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, i in enumerate(idx):
            outs[i] = dec[k * n:(k + 1) * n]
        print("PROGRESS", start + len(idx), len(texts), flush=True)
        if ckpt:
            json.dump(outs, open(ckpt, "w"), ensure_ascii=False)
    return outs
