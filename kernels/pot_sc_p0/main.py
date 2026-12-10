import math
import re
from decimal import Decimal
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
        if len(tok.split(".")[1]) > 8:
            tok = format(Decimal(tok).quantize(Decimal("1e-6")), "f")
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


import re
import subprocess
import sys


MAX_NEW = 100
POT_BATCH = 8

HEADER = (
    "Ти розв'язуєш шкільні задачі з математики. Напиши короткий Python-код, який обчислює відповідь і друкує її через print. "
    "Використовуй Fraction з модуля fractions для дробів і Decimal з модуля decimal для десяткових чисел (десяткова кома в умові це крапка в коді). "
    "Для остачі й цілочисельного ділення використовуй % і //. Друкуй лише число без одиниць виміру. Без коментарів і без пояснень. Відповідай лише кодом, без markdown-розмітки.\n\n"
)

EXAMPLES = [
    ("Обчисли: 26,38 - 23,3", "from decimal import Decimal\nprint(Decimal('26.38') - Decimal('23.3'))"),
    ("Знайди найбільший спільний дільник чисел 128 і 144.", "import math\nprint(math.gcd(128, 144))"),
    ("Округли число 465501 до тисяч.", "print(round(465501 / 1000) * 1000)"),
    ("Знайди середнє арифметичне чисел 10, 14 і 21.", "from fractions import Fraction\nprint(Fraction(10 + 14 + 21, 3))"),
    ("Розв'яжи рівняння: x : 4 = 15", "print(15 * 4)"),
    ("Запиши в кілограмах: 3 ц 5 кг.", "print(3 * 100 + 5)"),
    ("Переведи 2400 с у хвилини.", "print(2400 // 60)"),
    ("Виділи цілу частину неправильного дробу 17/5.", "print(17 // 5)"),
    ("Яхта пливе рівномірно й долає 70 км за 5 год. Знайди швидкість руху в км/год.", "print(70 // 5)"),
    ("Скороти дріб 140/200 повністю. Який чисельник має скорочений дріб?", "from fractions import Fraction\nprint(Fraction(140, 200).numerator)"),
]

PRELUDE = "from fractions import Fraction\nfrom decimal import Decimal\nimport math\n"


def make_prompt(statement, examples=None, hints=None):
    msgs = []
    for i, (q, code) in enumerate(examples or EXAMPLES):
        msgs.append({"role": "user", "content": (HEADER if i == 0 else "") + f"Задача: {q}"})
        msgs.append({"role": "assistant", "content": code})
    tail = f"\nПідказки: {hints}" if hints else ""
    msgs.append({"role": "user", "content": f"Задача: {statement}{tail}"})
    return msgs


def code_of(raw):
    text = raw.split("Задача:")[0]
    m = re.search(r"```(?:python)?\s*(.*?)(?:```|$)", text, re.S)
    return (m.group(1) if m else text).strip()


def run_code(code):
    try:
        r = subprocess.run([sys.executable, "-c", PRELUDE + code], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return canonical(lines[-1]) if r.returncode == 0 and lines else None


import json


OUT = "/kaggle/working"
SHOTS = 6
FR = "from fractions import Fraction\n"
EXTRA = {
    "D-MUL10": [
        ("Обчисли: 391 : 100", FR + "print(Fraction(391, 100))"),
        ("Обчисли: 3,25 : 10", "from decimal import Decimal\nprint(Decimal('3.25') / 10)"),
        ("Обчисли: 6 : 10", FR + "print(Fraction(6, 10))"),
    ],
    "F-MIXED": [
        ("Запиши неправильний дріб 23/4 мішаним числом. Яка в нього дробова частина?", FR + "print(Fraction(23 % 4, 4))"),
        ("Запиши неправильний дріб 17/6 мішаним числом. Яка в нього дробова частина?", FR + "print(Fraction(17 % 6, 6))"),
    ],
}


def pred_of(raws):
    return [run_code(code_of(r)) for r in raws]


def mine(tok, model, rest, weak):
    rows = rest[rest["skill"].isin(weak)].reset_index(drop=True)
    prompts = [make_prompt(r.statement, hints=" ".join(json.loads(r.hints))) for r in rows.itertuples()]
    raws = generate(tok, model, prompts, MAX_NEW, batch=POT_BATCH, ckpt=OUT + "/ck_mine.json")
    rows["code"] = [code_of(r) for r in raws]
    rows["pred"] = pred_of(raws)
    good = rows[rows["pred"] == rows["answer"].map(canonical)]
    print("MINED", len(good), "of", len(rows), json.dumps(good["skill"].value_counts().to_dict()), flush=True)
    return good


def shots_for(good):
    out = {}
    for skill, g in good.groupby("skill"):
        g = g.drop_duplicates("code").sample(min(SHOTS, len(g)), random_state=SEED)
        out[skill] = EXTRA.get(skill, []) + list(zip(g["statement"], g["code"]))
    return out


import json
import time


ACTIVE = "mamay"
RUN_TEST = True
WEAK = ["D-MUL10", "F-MIXED", "F-REDUCE", "P-PCT", "U-LEN", "U-MASS"]
N = 5
SAMPLE_BATCH = 3
PART = 0
PARTS = 3


def vote_rows(tok, model, df, shots, ckpt):
    prompts = [make_prompt(r.statement, examples=shots.get(r.skill)) for r in df.itertuples()]
    raws = sample(tok, model, prompts, MAX_NEW, N, batch=SAMPLE_BATCH, ckpt=ckpt)
    return [json.dumps([run_code(code_of(x)) for x in row], ensure_ascii=False) for row in raws]


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    shots = shots_for(mine(tok, model, rest, WEAK))
    if PART == 0:
        val = val.copy()
        val["samples"] = vote_rows(tok, model, val, shots, OUT + "/ck_val.json")
        val[["id", "skill", "answer", "samples"]].to_csv(OUT + "/val_samples.csv", index=False)
        print("VAL_DONE", flush=True)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.iloc[PART::PARTS].copy()
    test["samples"] = vote_rows(tok, model, test, shots, OUT + "/ck_test.json")
    test[["id", "skill", "samples"]].to_csv(OUT + "/test_samples.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
