import json

from common import *
from llm import *
from pot_lib import *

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
