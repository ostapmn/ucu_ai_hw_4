import os
import subprocess
import sys
import time

for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.count("/") - 2
    if depth <= 4:
        print("TREE", root, files[:4])

t = time.time()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("PIP", r.returncode, round(time.time() - t), r.stderr[-300:])

from vllm import LLM, SamplingParams

llm = LLM("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", dtype="float16", max_model_len=2048, gpu_memory_utilization=0.9)
prompt = [{"role": "user", "content": "Обчисли: 339 + 612. Розв'яжи крок за кроком і закінчи рядком Відповідь: <число>"}]
t = time.time()
out = llm.chat([prompt] * 64, SamplingParams(temperature=0, max_tokens=256))
print("GEN", round(time.time() - t, 1), repr(out[0].outputs[0].text[:300]))
print("SMOKE2 DONE")
