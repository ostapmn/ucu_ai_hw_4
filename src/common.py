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
