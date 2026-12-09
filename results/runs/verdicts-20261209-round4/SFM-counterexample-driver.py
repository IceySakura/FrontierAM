import base64, json, math, subprocess, sys
import numpy as np

w = [12, 2, 27, 35, 1]
m = [-3.05, -0.36, -2.45, -1.63, -0.55]
n, B = 5, 25

def f(mask):
    idx = [i for i in range(n) if mask[i]]
    return (math.sqrt(sum(w[i] for i in idx)) if idx else 0.0) + sum(m[i] for i in idx)

p = subprocess.Popen([sys.executable, '-B', 'solve.py'], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True, bufsize=1)
p.stdin.write(json.dumps({"n": n, "budget": B}) + "\n"); p.stdin.flush()
used = 0
while True:
    line = p.stdout.readline()
    if not line:
        break
    msg = json.loads(line)
    if msg.get("op") == "result":
        S = msg["subset"]
        print(f"求解器返回 {S}, f = {f([i in S for i in range(n)]):.6f}")
        print(f"用掉查询 {used} / {B}")
        print(f"真实极小 [0, 1, 4], f* = {f([True, True, False, False, True]):.6f}")
        print("=> 定理 2 的精确性在 n=5, B=4n+5=25 上不成立" if S != [0, 1, 4]
              else "=> 求解器找到了极小集，反例不成立")
        break
    raw = base64.b64decode(msg["bits_b64"])
    cnt = msg["count"]
    per = len(raw) // cnt
    vals = []
    for k in range(cnt):
        bits = np.unpackbits(np.frombuffer(raw[k*per:(k+1)*per], dtype=np.uint8),
                             bitorder="little")[:n].astype(bool)
        vals.append(f(bits))
    used += cnt
    p.stdin.write(json.dumps({"values": vals}) + "\n"); p.stdin.flush()
