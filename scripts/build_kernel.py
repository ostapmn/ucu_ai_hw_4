import json
import os
import sys

name = sys.argv[1]
variant = sys.argv[2] if len(sys.argv) > 2 else name
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
common = open(f"{root}/src/common.py").read()
body = open(f"{root}/src/{name}.py").read().replace("from common import *\n", "")
body = body.replace("RUN_TEST = True", "RUN_TEST = False") if variant.endswith("_val") else body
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
json.dump(meta, open(f"{out}/kernel-metadata.json", "w"), indent=2)
