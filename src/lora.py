import json
import random
import re
import subprocess
import sys
import time

from common import *
from llm import *
from pot_lib import *
from shots import *

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
    import peft

ACTIVE = "mamay"
RUN_TEST = True
SMOKE = False
EPOCHS = 2
LR = 2e-4
RANK = 16
MICRO = 4
ACCUM = 4
RETRY = 4
TARGETS = r"^(?!.*vision).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def short_prompt(statement):
    return [{"role": "user", "content": HEADER + f"Задача: {statement}"}]


def load_bf16(name):
    path = path_of(name)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager")
    return tok, model


def mine_prompts(df):
    return [make_prompt(r.statement, examples=EXTRA.get(r.skill), hints=" ".join(json.loads(r.hints))) for r in df.itertuples()]


def mine_all(tok, model, rest):
    rows = rest.copy().reset_index(drop=True)
    raws = generate(tok, model, mine_prompts(rows), MAX_NEW, batch=POT_BATCH, ckpt=OUT + "/ck_mine.json")
    rows["code"] = [code_of(r) for r in raws]
    rows["pred"] = pred_of(raws)
    gold = rows["answer"].map(canonical)
    rows["ok"] = rows["pred"] == gold
    print("MINE_GREEDY", int(rows["ok"].sum()), "of", len(rows), flush=True)
    bad = rows[~rows["ok"]]
    if len(bad):
        retry = sample(tok, model, mine_prompts(bad), MAX_NEW, RETRY, batch=3, ckpt=OUT + "/ck_retry.json")
        for (i, r), outs in zip(bad.iterrows(), retry):
            for raw in outs:
                if run_code(code_of(raw)) == canonical(r["answer"]):
                    rows.at[i, "code"] = code_of(raw)
                    rows.at[i, "ok"] = True
                    break
    good = rows[rows["ok"]].copy()
    print("MINE_FINAL", len(good), "of", len(rows), json.dumps(good["skill"].value_counts().to_dict(), ensure_ascii=False), flush=True)
    return good


def build_sft(good, val, test):
    blocked = set(map(norm, val["statement"])) | set(map(norm, test["statement"]))
    keep = good[~good["statement"].map(norm).isin(blocked)]
    keep = keep.drop_duplicates("statement")
    print("LEAK_DROPPED", len(good) - len(keep), "SFT_ROWS", len(keep), flush=True)
    pairs = list(zip(keep["statement"], keep["code"])) + [p for ps in EXTRA.values() for p in ps]
    overlap = len({norm(s) for s, _ in pairs} & blocked)
    print("LEAK_CHECK_OVERLAP", overlap, flush=True)
    return pairs, keep


def encode(tok, pairs):
    data = []
    for statement, code in pairs:
        prompt = tok(chat_text(tok, short_prompt(statement)), add_special_tokens=False)["input_ids"]
        target = tok(code + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
        data.append((prompt + target, [-100] * len(prompt) + target))
    return data


def batchify(rows, pad):
    width = max(len(x) for x, _ in rows)
    ids = [x + [pad] * (width - len(x)) for x, _ in rows]
    labels = [y + [-100] * (width - len(y)) for _, y in rows]
    mask = [[1] * len(x) + [0] * (width - len(x)) for x, _ in rows]
    return [torch.tensor(t).to("cuda:0") for t in (ids, mask, labels)]


def train(tok, model, data):
    cfg = peft.LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = peft.get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = EPOCHS * (len(data) // (MICRO * ACCUM))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps))) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = random.Random(SEED)
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        order = list(range(len(data)))
        rng.shuffle(order)
        usable = len(order) // (MICRO * ACCUM) * (MICRO * ACCUM)
        for start in range(0, usable, MICRO * ACCUM):
            total = 0.0
            for k in range(ACCUM):
                idx = order[start + k * MICRO:start + (k + 1) * MICRO]
                ids, mask, labels = batchify([data[i] for i in idx], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / ACCUM
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0:
                print("STEP", step, steps, round(total, 4), flush=True)
    model.save_pretrained(OUT + "/adapter")
    model.eval()
    model.config.use_cache = True
    return model.merge_and_unload()


def run(tok, model, df, ckpt):
    raws = generate(tok, model, [short_prompt(s) for s in df["statement"]], MAX_NEW, batch=16, ckpt=ckpt)
    return raws, pred_of(raws)


def main():
    train_df, test = load()
    rest, val = split_val(train_df)
    if SMOKE:
        rest, val, test = rest.sample(48, random_state=SEED), val.head(16), test.head(16)
    tok, model = load_bf16(ACTIVE)
    good = mine_all(tok, model, rest)
    pairs, keep = build_sft(good, val, test)
    keep[["id", "skill", "statement", "code", "answer"]].to_csv(OUT + "/sft_rows.csv", index=False)
    model = train(tok, model, encode(tok, pairs))
    val = val.copy()
    val["raw"], val["pred"] = run(tok, model, val, OUT + "/ck_val.json")
    print("VAL", round(accuracy(val), 4), flush=True)
    print("SKILLS", json.dumps(per_skill(val), ensure_ascii=False), flush=True)
    val.to_csv(OUT + "/val_lora.csv", index=False)
    if not RUN_TEST:
        return
    t = time.time()
    test = test.copy()
    test["raw"], test["pred"] = run(tok, model, test, OUT + "/ck_test.json")
    test.to_csv(OUT + "/test_lora.csv", index=False)
    print("TEST_DONE", round(time.time() - t), flush=True)


main()
