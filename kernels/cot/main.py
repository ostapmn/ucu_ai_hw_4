import math
import re
from fractions import Fraction

import pandas as pd

DATA = "/kaggle/input/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026"
SEED = 42
VAL_FRAC = 0.2

NUM = r"-?\d+(?:[  ]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def load(data_dir=DATA):
    train = pd.read_csv(f"{data_dir}/train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(f"{data_dir}/test.csv", dtype=str, keep_default_na=False)
    return train, test


def split_val(train):
    val = train.groupby("skill", group_keys=False).sample(frac=VAL_FRAC, random_state=SEED)
    rest = train.drop(val.index)
    return rest.reset_index(drop=True), val.reset_index(drop=True)


def fmt(f):
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def fmt_decimal(f):
    d = f.limit_denominator(10 ** 9)
    text = format(float(d), "f") if abs(float(d)) < 1e15 else str(d)
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return text


def canonical(text):
    s = str(text).strip().replace("\u00a0", " ")
    m = re.search(NUM, s)
    if not m:
        return None
    tok = re.sub(r"\s+", "", m.group(0)) if "/" in m.group(0) else m.group(0).replace(" ", "")
    tok = tok.replace(",", ".")
    try:
        if "/" in tok:
            a, b = tok.split("/")
            f = Fraction(a) / Fraction(b)
            return fmt(f) if "." not in a else fmt_decimal(f)
    except (ValueError, ZeroDivisionError):
        return None
    if "." in tok:
        tok = tok.rstrip("0").rstrip(".")
    return tok if tok not in ("", "-") else "0"


def extract(text):
    parts = re.split(r"Відповідь\s*[:：]", text)
    if len(parts) < 2:
        nums = re.findall(NUM, text)
        return canonical(nums[-1]) if nums else None
    return canonical(parts[-1])


def accuracy(df, pred_col="pred", gold_col="answer"):
    ok = df[pred_col].fillna("") == df[gold_col].map(lambda x: canonical(x) or x)
    return ok.mean()


def per_skill(df, pred_col="pred", gold_col="answer"):
    ok = df[pred_col].fillna("") == df[gold_col].map(lambda x: canonical(x) or x)
    return ok.groupby(df["skill"]).mean().round(3).to_dict()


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
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def generate(tok, model, contents, max_new, batch=BATCH, stop=None, ckpt=None):
    texts = [chat_text(tok, c) for c in contents]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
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


import json
import time


SKILLS = ["AVG", "D-MUL10", "EQ-ADD-SUB", "EQ-MUL", "F-MIXED", "F-REDUCE", "G-AREA", "G-PERIM", "G-VOL", "MOTION", "N-ORDER", "N-POWER", "P-PCT", "U-LEN", "U-MASS", "U-TIME", "WORD-1", "WORD-2"]
MAX_NEW = 320

SYSTEM = (
    "Ти розв'язуєш задачі з математики для 5 класу українською. Міркуй стисло, крок за кроком. "
    "В останньому рядку напиши лише: Відповідь: <число>. "
    "Число без одиниць виміру: ціле без пробілів, десятковий дріб з крапкою без зайвих нулів, "
    "звичайний дріб у вигляді a/b у нескоротному вигляді."
)


def main():
    train, test = load()
    sub = test[test["skill"].isin(SKILLS)].reset_index(drop=True)
    tok, model = load_model("mamay")
    t = time.time()
    sub["raw"] = generate(tok, model, [f"{SYSTEM}\n\nЗадача: {s}" for s in sub["statement"]], MAX_NEW, ckpt="/kaggle/working/cot_partial.json")
    sub.to_csv("/kaggle/working/test_cot.csv", index=False)
    print("TEST_DONE", len(sub), round(time.time() - t), flush=True)


main()
