"""Run a resumable job and restart it when its output file stops growing, e.g. after the laptop slept and CUDA hangs:
  keep_running.py <file that must grow> <max quiet seconds> -- <command ...>
Sleep itself does not count: only time during which this watchdog was awake is added up. Stops only the process it started."""
import subprocess
import sys
import time
from pathlib import Path

out, quiet, cmd = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[4:]
size = lambda: out.stat().st_mtime_ns if out.exists() else 0  # noqa: E731
fails = 0
while True:
    p, last, idle, t0 = subprocess.Popen(cmd), size(), 0.0, time.time()
    began = last
    while p.poll() is None and idle < quiet:
        time.sleep(10)
        idle, last = (0.0, size()) if size() != last else (idle + 10, last)
    if p.poll() is None:
        print(f"no output for {idle:.0f} s, restarting", flush=True)
        p.kill()
        p.wait()
    elif p.returncode == 0:
        print("finished", flush=True)
        break
    else:
        print(f"exit code {p.returncode}, restarting", flush=True)
    fails = 0 if size() != began else fails + 1
    if fails >= 5:
        sys.exit("five restarts without any progress, giving up")
    time.sleep(20)
