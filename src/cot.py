import json
import time

from common import *
from llm import *

SKILLS = ["AVG", "D-MUL10", "EQ-ADD-SUB", "EQ-MUL", "F-MIXED", "F-REDUCE", "G-AREA", "G-PERIM", "G-VOL", "MOTION", "N-ORDER", "N-POWER", "P-PCT", "U-LEN", "U-MASS", "U-TIME", "WORD-1", "WORD-2"]
MAX_NEW = 320

SYSTEM = (
    "Ти розв'язуєш задачі з математики для 5 класу українською. Міркуй стисло, крок за кроком. "
    "В останньому рядку напиши лише: Відповідь: <число>. "
    "Число без одиниць виміру: ціле без пробілів, десятковий дріб з крапкою без зайвих нулів, "
    "звичайний дріб у вигляді a/b у нескоротному вигляді."
)


def main():
    train, test = load()
    sub = test[test["skill"].isin(SKILLS)].reset_index(drop=True)
    tok, model = load_model("mamay")
    t = time.time()
    sub["raw"] = generate(tok, model, [f"{SYSTEM}\n\nЗадача: {s}" for s in sub["statement"]], MAX_NEW, ckpt="/kaggle/working/cot_partial.json")
    sub.to_csv("/kaggle/working/test_cot.csv", index=False)
    print("TEST_DONE", len(sub), round(time.time() - t), flush=True)


main()
