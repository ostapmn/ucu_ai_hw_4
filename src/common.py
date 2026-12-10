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


def canonical(text):
    s = str(text).strip().replace(" ", " ")
    m = re.search(NUM, s)
    if not m:
        return None
    tok = re.sub(r"\s+", "", m.group(0)) if "/" in m.group(0) else m.group(0).replace(" ", "")
    tok = tok.replace(",", ".")
    if "/" in tok:
        a, b = tok.split("/")
        if int(b) == 0:
            return None
        f = Fraction(int(a), int(b))
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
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
