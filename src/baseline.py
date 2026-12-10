import json
import os
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import kagglehub
import torch
from common import *
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "gemma": "google/gemma-3/transformers/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
ACTIVE = ["mamay"]
RUN_TEST = True
BATCH = 24
MAX_NEW = 400

SYSTEM = (
    "Ти розв'язуєш задачі з математики для 5 класу українською. Міркуй стисло, крок за кроком. "
    "В останньому рядку напиши лише: Відповідь: <число>. "
    "Число без одиниць виміру: ціле без пробілів, десятковий дріб з крапкою без зайвих нулів, "
    "звичайний дріб у вигляді a/b у нескоротному вигляді."
)


def path_of(name):
    ref = MODELS[name]
    return kagglehub.model_download(ref) if ref.startswith("google/") else ref


def load_model(name):
    path = path_of(name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, device_map="auto", max_memory={0: "6GiB", 1: "10GiB"})
    return tok, model


def prompt(tok, statement):
    msgs = [{"role": "user", "content": f"{SYSTEM}\n\nЗадача: {statement}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(tok, model, statements):
    texts = [prompt(tok, s) for s in statements]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, d in zip(idx, dec):
            outs[i] = d
        print("PROGRESS", start + len(idx), len(texts), flush=True)
    return outs


def run_val(name, val):
    tok, model = load_model(name)
    t = time.time()
    val = val.copy()
    val["raw"] = generate(tok, model, val["statement"].tolist())
    val["pred"] = val["raw"].map(extract)
    print("VAL", name, round(accuracy(val), 4), round(time.time() - t), flush=True)
    print("SKILLS", name, json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv(f"/kaggle/working/val_{name}.csv", index=False)
    return tok, model, accuracy(val)


def main():
    train, test = load()
    rest, val = split_val(train)
    results = {}
    best = None
    for name in ACTIVE:
        tok, model, acc = run_val(name, val)
        results[name] = acc
        if best is None or acc > best[0]:
            best = (acc, name, tok, model)
        else:
            del model
            torch.cuda.empty_cache()
    if not RUN_TEST:
        return
    acc, name, tok, model = best
    print("BEST", name, acc, flush=True)
    t = time.time()
    test = test.copy()
    test["raw"] = generate(tok, model, test["statement"].tolist())
    test["answer"] = test["raw"].map(extract).fillna("0")
    test[["id", "answer"]].to_csv("/kaggle/working/submission.csv", index=False)
    test.to_csv("/kaggle/working/test_raw.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
