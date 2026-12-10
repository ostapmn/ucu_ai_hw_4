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
import re
import subprocess
import sys
import time


ACTIVE = "mamay"
RUN_TEST = True
MAX_NEW = 160
POT_BATCH = 8
STOP = ["\n```"]

HEADER = (
    "Ти розв'язуєш шкільні задачі з математики. Напиши короткий Python-код, який обчислює відповідь і друкує її через print. "
    "Використовуй Fraction з модуля fractions для дробів і Decimal з модуля decimal для десяткових чисел (десяткова кома в умові це крапка в коді). "
    "Для остачі й цілочисельного ділення використовуй % і //. Друкуй лише число без одиниць виміру. Без коментарів і без пояснень. Відповідай тільки кодом у блоці ```python.\n\n"
)

EXAMPLES = (
    "Задача: Обчисли: 26,38 - 23,3\n```python\nfrom decimal import Decimal\nprint(Decimal('26.38') - Decimal('23.3'))\n```\n\n"
    "Задача: Знайди найбільший спільний дільник чисел 128 і 144.\n```python\nimport math\nprint(math.gcd(128, 144))\n```\n\n"
    "Задача: Округли число 465501 до тисяч.\n```python\nprint(round(465501 / 1000) * 1000)\n```\n\n"
    "Задача: Знайди середнє арифметичне чисел 10, 14 і 21.\n```python\nfrom fractions import Fraction\nprint(Fraction(10 + 14 + 21, 3))\n```\n\n"
    "Задача: Розв'яжи рівняння: x : 4 = 15\n```python\nprint(15 * 4)\n```\n\n"
    "Задача: Запиши в кілограмах: 3 ц 5 кг.\n```python\nprint(3 * 100 + 5)\n```\n\n"
    "Задача: Переведи 2400 с у хвилини.\n```python\nprint(2400 // 60)\n```\n\n"
    "Задача: Виділи цілу частину неправильного дробу 17/5.\n```python\nprint(17 // 5)\n```\n\n"
    "Задача: Яхта пливе рівномірно й долає 70 км за 5 год. Знайди швидкість руху в км/год.\n```python\nprint(70 // 5)\n```\n\n"
    "Задача: Скороти дріб 140/200 повністю. Який чисельник має скорочений дріб?\n```python\nfrom fractions import Fraction\nprint(Fraction(140, 200).numerator)\n```\n\n"
)

PRELUDE = "from fractions import Fraction\nfrom decimal import Decimal\nimport math\n"


def make_prompt(statement):
    return HEADER + EXAMPLES + f"Задача: {statement}\n```python\n"


def code_of(raw):
    m = re.search(r"```python\s*(.*?)```", raw, re.S)
    if m:
        return m.group(1).strip()
    return re.sub(r"^```python\s*", "", raw.strip()).split("```")[0].strip()


def run_code(code):
    try:
        r = subprocess.run([sys.executable, "-c", PRELUDE + code], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return canonical(lines[-1]) if r.returncode == 0 and lines else None


def solve(tok, model, statements):
    raws = generate(tok, model, [make_prompt(s) for s in statements], MAX_NEW, batch=POT_BATCH, stop=STOP)
    return raws, [run_code(code_of(r)) for r in raws]


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    t = time.time()
    val = val.copy()
    val["raw"], val["pred"] = solve(tok, model, val["statement"].tolist())
    print("VAL", ACTIVE, round(accuracy(val), 4), round(time.time() - t), "none", int(val["pred"].isna().sum()), flush=True)
    print("SKILLS", json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv("/kaggle/working/val_pot.csv", index=False)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.copy()
    test["raw"], pred = solve(tok, model, test["statement"].tolist())
    test["pred"] = pred
    test["answer"] = pd.Series(pred, index=test.index).fillna("0")
    test[["id", "answer"]].to_csv("/kaggle/working/submission.csv", index=False)
    test.to_csv("/kaggle/working/test_raw.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
