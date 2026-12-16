"""Unprivileged JSONL relay, independent of pools, oracle, labels and scores."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def alarm(*_):
    raise TimeoutError("solver timeout")


def serve(directory, kind, trial):
    cmd = ["./run.sh"]
    if kind == "trial":
        cmd = [sys.executable, "reference.py", "--trial", trial]
    env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
           "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    signal.alarm(30)
    proc = subprocess.Popen(cmd, cwd=directory, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return
            proc.stdin.write(line)
            proc.stdin.flush()
            reply = proc.stdout.readline()
            if not reply:
                raise ValueError("missing result")
            final = json.loads(reply)["type"] == "result"
            sys.stdout.buffer.write(reply)
            sys.stdout.buffer.flush()
            if final:
                return
    finally:
        signal.alarm(0)
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, alarm)
    print('{"type":"ready"}', flush=True)
    for line in sys.stdin.buffer:
        try:
            serve(sys.argv[1], sys.argv[2], json.loads(line)["trial"])
        except (TimeoutError, ValueError, BrokenPipeError):
            print('{"type":"failed"}', flush=True)
            break
