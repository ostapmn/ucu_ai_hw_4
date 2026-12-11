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
import random
import re
import subprocess
import sys
import time


subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    import peft

ACTIVE = "mamay"
RUN_TEST = True
SMOKE = False
EPOCHS = 2
LR = 2e-4
RANK = 16
MICRO = 4
ACCUM = 4
RETRY = 4
TARGETS = r"^(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def short_prompt(statement):
    return [{"role": "user", "content": HEADER + f"Задача: {statement}"}]


def load_bf16(name):
    path = path_of(name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager")
    return tok, model


def mine_prompts(df):
    return [make_prompt(r.statement, examples=EXTRA.get(r.skill), hints=" ".join(json.loads(r.hints))) for r in df.itertuples()]


def mine_all(tok, model, rest):
    rows = rest.copy().reset_index(drop=True)
    raws = generate(tok, model, mine_prompts(rows), MAX_NEW, batch=POT_BATCH, ckpt=OUT + "/ck_mine.json")
    rows["code"] = [code_of(r) for r in raws]
    rows["pred"] = pred_of(raws)
    gold = rows["answer"].map(canonical)
    rows["ok"] = rows["pred"] == gold
    print("MINE_GREEDY", int(rows["ok"].sum()), "of", len(rows), flush=True)
    bad = rows[~rows["ok"]]
    if len(bad):
        retry = sample(tok, model, mine_prompts(bad), MAX_NEW, RETRY, batch=3, ckpt=OUT + "/ck_retry.json")
        for (i, r), outs in zip(bad.iterrows(), retry):
            for raw in outs:
                if run_code(code_of(raw)) == canonical(r["answer"]):
                    rows.at[i, "code"] = code_of(raw)
                    rows.at[i, "ok"] = True
                    break
    good = rows[rows["ok"]].copy()
    print("MINE_FINAL", len(good), "of", len(rows), json.dumps(good["skill"].value_counts().to_dict(), ensure_ascii=False), flush=True)
    return good


def build_sft(good, val, test):
    blocked = set(map(norm, val["statement"])) | set(map(norm, test["statement"]))
    keep = good[~good["statement"].map(norm).isin(blocked)]
    keep = keep.drop_duplicates("statement")
    print("LEAK_DROPPED", len(good) - len(keep), "SFT_ROWS", len(keep), flush=True)
    pairs = list(zip(keep["statement"], keep["code"])) + [p for ps in EXTRA.values() for p in ps]
    overlap = len({norm(s) for s, _ in pairs} & blocked)
    print("LEAK_CHECK_OVERLAP", overlap, flush=True)
    return pairs, keep


def encode(tok, pairs):
    data = []
    for statement, code in pairs:
        prompt = tok(chat_text(tok, short_prompt(statement)), add_special_tokens=False)["input_ids"]
        target = tok(code + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
        data.append((prompt + target, [-100] * len(prompt) + target))
    return data


def batchify(rows, pad):
    width = max(len(x) for x, _ in rows)
    ids = [x + [pad] * (width - len(x)) for x, _ in rows]
    labels = [y + [-100] * (width - len(y)) for _, y in rows]
    mask = [[1] * len(x) + [0] * (width - len(x)) for x, _ in rows]
    return [torch.tensor(t).to("cuda:0") for t in (ids, mask, labels)]


def train(tok, model, data):
    cfg = peft.LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = peft.get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = EPOCHS * (len(data) // (MICRO * ACCUM))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps))) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = random.Random(SEED)
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        order = list(range(len(data)))
        rng.shuffle(order)
        usable = len(order) // (MICRO * ACCUM) * (MICRO * ACCUM)
        for start in range(0, usable, MICRO * ACCUM):
            total = 0.0
            for k in range(ACCUM):
                idx = order[start + k * MICRO:start + (k + 1) * MICRO]
                ids, mask, labels = batchify([data[i] for i in idx], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / ACCUM
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0:
                print("STEP", step, steps, round(total, 4), flush=True)
    model.save_pretrained(OUT + "/adapter")
    model.eval()
    model.config.use_cache = True
    return model.merge_and_unload()


def run(tok, model, df, ckpt):
    raws = generate(tok, model, [short_prompt(s) for s in df["statement"]], MAX_NEW, batch=16, ckpt=ckpt)
    return raws, pred_of(raws)


def main():
    train_df, test = load()
    rest, val = split_val(train_df)
    if SMOKE:
        rest, val, test = rest.sample(48, random_state=SEED), val.head(16), test.head(16)
    tok, model = load_bf16(ACTIVE)
    good = mine_all(tok, model, rest)
    pairs, keep = build_sft(good, val, test)
    keep[["id", "skill", "statement", "code", "answer"]].to_csv(OUT + "/sft_rows.csv", index=False)
    model = train(tok, model, encode(tok, pairs))
    val = val.copy()
    val["raw"], val["pred"] = run(tok, model, val, OUT + "/ck_val.json")
    print("VAL", round(accuracy(val), 4), flush=True)
    print("SKILLS", json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv(OUT + "/val_lora.csv", index=False)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.copy()
    test["raw"], test["pred"] = run(tok, model, test, OUT + "/ck_test.json")
    test.to_csv(OUT + "/test_lora.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
