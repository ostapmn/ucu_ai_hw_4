import json
import time

from common import *
from llm import *
from pot_lib import *

ACTIVE = "mamay"
RUN_TEST = True


def solve(tok, model, statements):
    raws = generate(tok, model, [make_prompt(s) for s in statements], MAX_NEW, batch=POT_BATCH)
    return raws, [run_code(code_of(r)) for r in raws]


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    t = time.time()
    val = val.copy()
    val["raw"], val["pred"] = solve(tok, model, val["statement"].tolist())
    print("VAL", ACTIVE, round(accuracy(val), 4), round(time.time() - t), "none", int(val["pred"].isna().sum()), flush=True)
    print("SKILLS", json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv("/kaggle/working/val_pot.csv", index=False)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.copy()
    test["raw"], pred = solve(tok, model, test["statement"].tolist())
    test["pred"] = pred
    test["answer"] = pd.Series(pred, index=test.index).fillna("0")
    test[["id", "answer"]].to_csv("/kaggle/working/submission.csv", index=False)
    test.to_csv("/kaggle/working/test_raw.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
