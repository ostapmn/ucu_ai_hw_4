import json
import time

from common import *
from llm import *
from pot_lib import *
from shots import *

ACTIVE = "mamay"
RUN_TEST = True
WEAK = ["D-MUL10", "F-MIXED"]


def solve(tok, model, df, shots, ckpt):
    prompts = [make_prompt(r.statement, examples=shots.get(r.skill)) for r in df.itertuples()]
    raws = generate(tok, model, prompts, MAX_NEW, batch=POT_BATCH, ckpt=ckpt)
    return raws, pred_of(raws)


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    good = mine(tok, model, rest, WEAK)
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
