import subprocess
import sys
import time

t = time.time()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True)
print("PIP", r.returncode, round(time.time() - t), flush=True)

worker = '''
import time
import torch
from vllm import LLM, SamplingParams

n = torch.cuda.device_count()
print("GPUS", n, torch.__version__, flush=True)
llm = LLM("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", dtype="float32", tensor_parallel_size=n, disable_log_stats=True, max_model_len=2048, gpu_memory_utilization=0.9, enforce_eager=True)
prompt = [{"role": "user", "content": "Обчисли: 339 + 612. Розв'яжи крок за кроком і закінчи рядком Відповідь: <число>"}]
t = time.time()
out = llm.chat([prompt] * 128, SamplingParams(temperature=0, max_tokens=256))
dt = time.time() - t
toks = sum(len(o.outputs[0].token_ids) for o in out)
print("GEN", round(dt, 1), toks, round(toks / dt), repr(out[0].outputs[0].text[:300]), flush=True)
print("SMOKE5 DONE")
'''
open("/kaggle/working/worker.py", "w").write(worker)
r = subprocess.run([sys.executable, "/kaggle/working/worker.py"], capture_output=True, text=True)
print("RC", r.returncode)
print("\n".join(l for l in r.stdout.splitlines() if l.startswith(("GPUS", "GEN", "SMOKE5"))))
import re
print("ERRLINES", [l[:260] for l in r.stderr.splitlines() if re.search("Error|error|OOM|memory|not support", l)][:25])
