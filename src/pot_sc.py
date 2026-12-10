import json
import time

from common import *
from llm import *
from pot_lib import *
from shots import *

ACTIVE = "mamay"
RUN_TEST = True
WEAK = ["D-MUL10", "F-MIXED", "F-REDUCE", "P-PCT", "U-LEN", "U-MASS"]
N = 5
SAMPLE_BATCH = 3
PART = 0
PARTS = 1


def vote_rows(tok, model, df, shots, ckpt):
    prompts = [make_prompt(r.statement, examples=shots.get(r.skill)) for r in df.itertuples()]
    raws = sample(tok, model, prompts, MAX_NEW, N, batch=SAMPLE_BATCH, ckpt=ckpt)
    return [json.dumps([run_code(code_of(x)) for x in row], ensure_ascii=False) for row in raws]


def main():
    train, test = load()
    rest, val = split_val(train)
    tok, model = load_model(ACTIVE)
    shots = shots_for(mine(tok, model, rest, WEAK))
    if PART == 0:
        val = val.copy()
        val["samples"] = vote_rows(tok, model, val, shots, OUT + "/ck_val.json")
        val[["id", "skill", "answer", "samples"]].to_csv(OUT + "/val_samples.csv", index=False)
        print("VAL_DONE", flush=True)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.iloc[PART::PARTS].copy()
    test["samples"] = vote_rows(tok, model, test, shots, OUT + "/ck_test.json")
    test[["id", "skill", "samples"]].to_csv(OUT + "/test_samples.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
