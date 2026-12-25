"""Start infer.py detached from the notebook kernel."""
import os
import subprocess
import sys

os.makedirs("/content/qwen-gsm8k-voting/batches", exist_ok=True)
log = open("/content/infer.log", "a")
env = os.environ.copy()
env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
env["PYTHONUNBUFFERED"] = "1"
proc = subprocess.Popen(
    [sys.executable, "-u", "/content/infer.py"],
    stdout=log,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=env,
)
open("/content/qwen-gsm8k-voting/pid", "w").write(str(proc.pid))
print("LAUNCHED", proc.pid)
