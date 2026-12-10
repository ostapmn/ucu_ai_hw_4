import json
import sys

import pandas as pd

sys.path.insert(0, "src")
import common as c

COT_VAL, POT_VAL, COT_TEST, POT_TEST, OUT = sys.argv[1:6]


def cot_pred(df):
    return df["raw"].map(c.extract)


def pot_pred(df):
    col = "pred" if "pred" in df.columns else "answer"
    return df[col].map(lambda x: None if pd.isna(x) else str(x))


def choose(cot_val, pot_val):
    ok_cot = (cot_pred(cot_val) == cot_val["answer"].map(c.canonical)).groupby(cot_val["skill"]).mean()
    ok_pot = (pot_pred(pot_val) == pot_val["answer"].map(c.canonical)).groupby(pot_val["skill"]).mean()
    return {k: ("pot" if ok_pot[k] > ok_cot[k] else "cot") for k in ok_cot.index}, ok_cot, ok_pot


def merge(df_cot, df_pot, plan):
    cot, pot = cot_pred(df_cot), pot_pred(df_pot)
    out = []
    for i in range(len(df_cot)):
        first, second = (pot[i], cot[i]) if plan[df_cot["skill"][i]] == "pot" else (cot[i], pot[i])
        pick = first if first not in (None, "") and not pd.isna(first) else second
        out.append("0" if pick in (None, "") or pd.isna(pick) else pick)
    return out


cot_val, pot_val = pd.read_csv(COT_VAL, dtype=str, keep_default_na=False), pd.read_csv(POT_VAL, dtype=str, keep_default_na=False)
plan, ok_cot, ok_pot = choose(cot_val, pot_val)
cot_val["hyb"] = merge(cot_val, pot_val, plan)
hyb_acc = (cot_val["hyb"] == cot_val["answer"].map(c.canonical)).mean()
print("PLAN", json.dumps(plan, ensure_ascii=False))
print("VAL cot", round(ok_cot.mean(), 3), "pot", round(ok_pot.mean(), 3), "hybrid(optimistic)", round(hyb_acc, 4))

t_cot = pd.read_csv(COT_TEST, dtype=str, keep_default_na=False)
t_pot = pd.read_csv(POT_TEST, dtype=str, keep_default_na=False)
assert (t_cot["id"] == t_pot["id"]).all()
sub = pd.DataFrame({"id": t_cot["id"], "answer": merge(t_cot, t_pot, plan)})
sub.to_csv(OUT, index=False)
print("WROTE", OUT, len(sub), sub["answer"].eq("0").sum())
