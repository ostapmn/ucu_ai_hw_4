import json
import sys

import pandas as pd

sys.path.insert(0, "src")
import common as c

POT_VAL, COT_VAL, POT_TEST, COT_TEST, OUT = sys.argv[1:6]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def pot_pred(df):
    col = "pred" if "pred" in df.columns else "answer"
    return df[col].map(lambda x: c.canonical(x) if x != "" else None)


def cot_pred(df):
    return df["raw"].map(c.extract)


pot_val, cot_val = read(POT_VAL), read(COT_VAL)
gold = pot_val["answer"].map(c.canonical)
ok_pot = (pot_pred(pot_val) == gold).groupby(pot_val["skill"]).mean()
ok_cot = (cot_pred(cot_val) == gold).groupby(cot_val["skill"]).mean()
plan = {k: ("cot" if ok_cot[k] > ok_pot[k] else "pot") for k in ok_pot.index}
print("PLAN cot skills", [k for k, v in plan.items() if v == "cot"])

pot_t, cot_t = read(POT_TEST), read(COT_TEST)
cot_map = dict(zip(cot_t["id"], cot_pred(cot_t)))
pot_map = dict(zip(pot_t["id"], pot_pred(pot_t)))
answers = []
for i, skill in zip(pot_t["id"], pot_t["skill"]):
    first, second = (cot_map.get(i), pot_map[i]) if plan[skill] == "cot" else (pot_map[i], cot_map.get(i))
    pick = first if first else second
    answers.append(pick if pick else "0")
sub = pd.DataFrame({"id": pot_t["id"], "answer": answers})
sample = read("data/sample_submission.csv")
sub = sample[["id"]].merge(sub, on="id", how="left")
sub["answer"] = sub["answer"].fillna("0")
sub.to_csv(OUT, index=False)
print("WROTE", OUT, len(sub), "zeros", int((sub["answer"] == "0").sum()))
