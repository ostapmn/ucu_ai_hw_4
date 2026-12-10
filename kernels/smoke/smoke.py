import glob
import subprocess
import sys
import urllib.request

import torch


def report(name, fn):
    try:
        print(name, "OK", fn())
    except Exception as e:
        print(name, "FAIL", type(e).__name__, str(e)[:200])


report("gpu", lambda: (torch.cuda.is_available(), torch.cuda.get_device_name(0)))
report("internet", lambda: urllib.request.urlopen("https://huggingface.co", timeout=15).status)
report("gemma_dirs", lambda: glob.glob("/kaggle/input/gemma-3/**/config.json", recursive=True)[:3])
report("competition_files", lambda: sorted(glob.glob("/kaggle/input/*/*.csv")))
report("pip_vllm", lambda: subprocess.run([sys.executable, "-m", "pip", "show", "vllm"], capture_output=True, text=True).stdout[:80])
report("pip_transformers", lambda: subprocess.run([sys.executable, "-m", "pip", "show", "transformers"], capture_output=True, text=True).stdout[:80])


def head(repo):
    from huggingface_hub import list_repo_files
    return list_repo_files(repo)[:6]


report("mamaylm", lambda: head("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"))
report("qwen3", lambda: head("Qwen/Qwen3-4B"))
print("SMOKE DONE")
