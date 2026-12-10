import sys

import pandas as pd

import common as c

POT_VAL, POT_TEST, SKILL_VAL, SKILL_TEST, OUT_VAL, OUT_TEST = sys.argv[1:7]
MARGIN = 3


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


pot_val, pot_test, skill_val, skill_test = map(read, (POT_VAL, POT_TEST, SKILL_VAL, SKILL_TEST))


def hits(df):
    gold = df["answer"].map(c.canonical)
    return (df["pred"].map(lambda x: c.canonical(x) if x else None) == gold).groupby(df["skill"]).sum()


old, new = hits(pot_val), hits(skill_val)
use = list(new.index) if new.sum() - old[new.index].sum() >= MARGIN else []
print("USE_SKILL", use, {s: (int(old[s]), int(new[s])) for s in new.index})
pot_val = pd.concat([pot_val[~pot_val["skill"].isin(use)], skill_val[skill_val["skill"].isin(use)]])
pot_test = pd.concat([pot_test[~pot_test["skill"].isin(use)], skill_test[skill_test["skill"].isin(use)]])
pot_val.to_csv(OUT_VAL, index=False)
pot_test.to_csv(OUT_TEST, index=False)
