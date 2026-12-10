import re
import subprocess
import sys

from common import *

MAX_NEW = 100
POT_BATCH = 8

HEADER = (
    "Ти розв'язуєш шкільні задачі з математики. Напиши короткий Python-код, який обчислює відповідь і друкує її через print. "
    "Використовуй Fraction з модуля fractions для дробів і Decimal з модуля decimal для десяткових чисел (десяткова кома в умові це крапка в коді). "
    "Для остачі й цілочисельного ділення використовуй % і //. Друкуй лише число без одиниць виміру. Без коментарів і без пояснень. Відповідай лише кодом, без markdown-розмітки.\n\n"
)

EXAMPLES = [
    ("Обчисли: 26,38 - 23,3", "from decimal import Decimal\nprint(Decimal('26.38') - Decimal('23.3'))"),
    ("Знайди найбільший спільний дільник чисел 128 і 144.", "import math\nprint(math.gcd(128, 144))"),
    ("Округли число 465501 до тисяч.", "print(round(465501 / 1000) * 1000)"),
    ("Знайди середнє арифметичне чисел 10, 14 і 21.", "from fractions import Fraction\nprint(Fraction(10 + 14 + 21, 3))"),
    ("Розв'яжи рівняння: x : 4 = 15", "print(15 * 4)"),
    ("Запиши в кілограмах: 3 ц 5 кг.", "print(3 * 100 + 5)"),
    ("Переведи 2400 с у хвилини.", "print(2400 // 60)"),
    ("Виділи цілу частину неправильного дробу 17/5.", "print(17 // 5)"),
    ("Яхта пливе рівномірно й долає 70 км за 5 год. Знайди швидкість руху в км/год.", "print(70 // 5)"),
    ("Скороти дріб 140/200 повністю. Який чисельник має скорочений дріб?", "from fractions import Fraction\nprint(Fraction(140, 200).numerator)"),
]

PRELUDE = "from fractions import Fraction\nfrom decimal import Decimal\nimport math\n"


def make_prompt(statement, examples=None, hints=None):
    msgs = []
    for i, (q, code) in enumerate(examples or EXAMPLES):
        msgs.append({"role": "user", "content": (HEADER if i == 0 else "") + f"Задача: {q}"})
        msgs.append({"role": "assistant", "content": code})
    tail = f"\nПідказки: {hints}" if hints else ""
    msgs.append({"role": "user", "content": f"Задача: {statement}{tail}"})
    return msgs


def code_of(raw):
    text = raw.split("Задача:")[0]
    m = re.search(r"```(?:python)?\s*(.*?)(?:```|$)", text, re.S)
    return (m.group(1) if m else text).strip()


def run_code(code):
    try:
        r = subprocess.run([sys.executable, "-c", PRELUDE + code], capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return None
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    return canonical(lines[-1]) if r.returncode == 0 and lines else None
