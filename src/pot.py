import json
import re
import subprocess
import sys
import time

from common import *
from llm import *

ACTIVE = "mamay"
RUN_TEST = True
MAX_NEW = 160
POT_BATCH = 8
STOP = ["\n```"]

HEADER = (
    "Ти розв'язуєш шкільні задачі з математики. Напиши короткий Python-код, який обчислює відповідь і друкує її через print. "
    "Використовуй Fraction з модуля fractions для дробів і Decimal з модуля decimal для десяткових чисел (десяткова кома в умові це крапка в коді). "
    "Для остачі й цілочисельного ділення використовуй % і //. Друкуй лише число без одиниць виміру. Без коментарів і без пояснень. Відповідай тільки кодом у блоці ```python.\n\n"
)

EXAMPLES = (
    "Задача: Обчисли: 26,38 - 23,3\n```python\nfrom decimal import Decimal\nprint(Decimal('26.38') - Decimal('23.3'))\n```\n\n"
    "Задача: Знайди найбільший спільний дільник чисел 128 і 144.\n```python\nimport math\nprint(math.gcd(128, 144))\n```\n\n"
    "Задача: Округли число 465501 до тисяч.\n```python\nprint(round(465501 / 1000) * 1000)\n```\n\n"
    "Задача: Знайди середнє арифметичне чисел 10, 14 і 21.\n```python\nfrom fractions import Fraction\nprint(Fraction(10 + 14 + 21, 3))\n```\n\n"
    "Задача: Розв'яжи рівняння: x : 4 = 15\n```python\nprint(15 * 4)\n```\n\n"
    "Задача: Запиши в кілограмах: 3 ц 5 кг.\n```python\nprint(3 * 100 + 5)\n```\n\n"
    "Задача: Переведи 2400 с у хвилини.\n```python\nprint(2400 // 60)\n```\n\n"
    "Задача: Виділи цілу частину неправильного дробу 17/5.\n```python\nprint(17 // 5)\n```\n\n"
    "Задача: Яхта пливе рівномірно й долає 70 км за 5 год. Знайди швидкість руху в км/год.\n```python\nprint(70 // 5)\n```\n\n"
    "Задача: Скороти дріб 140/200 повністю. Який чисельник має скорочений дріб?\n```python\nfrom fractions import Fraction\nprint(Fraction(140, 200).numerator)\n```\n\n"
)

PRELUDE = "from fractions import Fraction\nfrom decimal import Decimal\nimport math\n"


def make_prompt(statement):
    return HEADER + EXAMPLES + f"Задача: {statement}\n```python\n"


def code_of(raw):
    m = re.search(r"```python\s*(.*?)```", raw, re.S)
    if m:
        return m.group(1).strip()
    return re.sub(r"^```python\s*", "", raw.strip()).split("```")[0].strip()


def run_code(code):
    try:
        r = subprocess.run([sys.executable, "-c", PRELUDE + code], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return canonical(lines[-1]) if r.returncode == 0 and lines else None


def solve(tok, model, statements):
    raws = generate(tok, model, [make_prompt(s) for s in statements], MAX_NEW, batch=POT_BATCH, stop=STOP)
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
