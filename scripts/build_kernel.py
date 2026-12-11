import json
import os
import re
import sys

name = sys.argv[1]
variant = sys.argv[2] if len(sys.argv) > 2 else name
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
source = open(f"{root}/src/{name}.py").read()
mods = [m for m in ("common", "llm", "pot_lib", "shots") if m == "common" or f"from {m} import" in source]
strip = lambda t: re.sub(r"^from (common|llm|pot_lib|shots) import \*\n", "", t, flags=re.M)
body = strip(source)
common = strip("\n\n".join(open(f"{root}/src/{m}.py").read() for m in mods))
body = body.replace("RUN_TEST = True", "RUN_TEST = False") if "_val" in variant else body
body = body.replace('ACTIVE = ["mamay"]', 'ACTIVE = ["gemma"]').replace('ACTIVE = "mamay"', 'ACTIVE = "gemma"') if "gemma" in variant else body
body = body.replace("SMOKE = False", "SMOKE = True") if "_smoke" in variant else body
m = re.search(r"_p(\d)$", variant)
body = body.replace("PART = 0\nPARTS = 1", f"PART = {m.group(1)}\nPARTS = 3") if m else body
out = f"{root}/kernels/{variant}"
os.makedirs(out, exist_ok=True)
open(f"{out}/main.py", "w").write(common + "\n\n" + body)
meta = {
    "id": f"ostapmn/ucu-hw4-{variant.replace('_', '-')}",
    "title": f"ucu-hw4-{variant.replace('_', '-')}",
    "code_file": "main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "competition_sources": ["ukrainian-school-math-slm-hw4-ucu-ai-2026"],
}
if "gemma" in variant:
    meta["model_sources"] = ["google/gemma-3/transformers/gemma-3-4b-it/1"]
json.dump(meta, open(f"{out}/kernel-metadata.json", "w"), indent=2)
