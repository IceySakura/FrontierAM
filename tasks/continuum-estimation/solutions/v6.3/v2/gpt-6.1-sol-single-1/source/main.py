import json
import math
import os
from pathlib import Path
import sys

from continuum import estimate


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/inputs/input.json")
    target = Path(sys.argv[2] if len(sys.argv) > 2 else "/workspace/result/output.json")
    data = json.loads(source.read_text())
    fallback = float(data["y"][min(range(len(data["x"])), key=data["x"].__getitem__)])
    try:
        result = estimate(data["x"], data["y"])
    except Exception:
        result = fallback
    if not math.isfinite(result):
        result = fallback
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps({"estimate": float(result)}, allow_nan=False) + "\n")
    os.replace(temporary, target)


if __name__ == "__main__":
    main()
