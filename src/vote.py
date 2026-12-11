import json
import sys
from collections import Counter

import pandas as pd

import common as c

BASE, SAMPLES, OUT = sys.argv[1:4]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def value(x):
    try:
        return c.Fraction(x)
    except (ValueError, ZeroDivisionError):
        return None


def choose(greedy, samples):
    greedy = c.canonical(greedy) if greedy else greedy
    votes = Counter()
    form = {}
    for x in [greedy] * 2 + samples:
        if not x:
            continue
        v = value(x)
        key = v if v is not None else x
        votes[key] += 1
        form.setdefault(key, x)
    if not votes:
        return greedy
    top = votes.most_common(1)[0][0]
    return form[top]


base = read(BASE).set_index("id")
smp = read(SAMPLES).set_index("id")
base["pred"] = base["pred"].map(lambda x: c.canonical(x) if x else x)
base["voted"] = [choose(r.pred, [c.canonical(x) if x else "" for x in json.loads(smp.loc[i, "samples"])]) if i in smp.index else r.pred for i, r in base.iterrows()]
base.reset_index().to_csv(OUT, index=False)
if "answer" in base:
    gold = base["answer"].map(c.canonical)
    print("GREEDY", int((base["pred"] == gold).sum()), "VOTED", int((base["voted"] == gold).sum()), "OF", len(base))
