import json
import time

from common import *
from llm import *
from pot_lib import *

ACTIVE = "mamay"
RUN_TEST = True
WEAK = ["D-MUL10", "F-MIXED"]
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
OUT = "/kaggle/working"


def pred_of(raws):
    return [run_code(code_of(r)) for r in raws]


def mine(tok, model, rest):
    rows = rest[rest["skill"].isin(WEAK)].reset_index(drop=True)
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


def solve(tok, model, df, shots, ckpt):
    prompts = [make_prompt(r.statement, examples=shots.get(r.skill)) for r in df.itertuples()]
    raws = generate(tok, model, prompts, MAX_NEW, batch=POT_BATCH, ckpt=ckpt)
    return raws, pred_of(raws)


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    good = mine(tok, model, rest)
    shots = shots_for(good)
    good.to_csv(OUT + "/mined.csv", index=False)
    val = val[val["skill"].isin(WEAK)].copy()
    val["raw"], val["pred"] = solve(tok, model, val, shots, OUT + "/ck_val.json")
    print("VAL", round(accuracy(val), 4), flush=True)
    print("SKILLS", json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv(OUT + "/val_skill.csv", index=False)
    if not RUN_TEST:
        return
    t = time.time()
    test = test[test["skill"].isin(WEAK)].copy()
    test["raw"], test["pred"] = solve(tok, model, test, shots, OUT + "/ck_test.json")
    test.to_csv(OUT + "/test_skill.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
