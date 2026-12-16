"""Single-trajectory NPY entry point."""
import json
from pathlib import Path
import sys

import numpy as np

from estimator import estimate


if __name__ == "__main__":
    settings = json.loads(Path(__file__).with_name("parameters.json").read_text())
    x = np.load(sys.argv[1], allow_pickle=False)
    np.save(sys.argv[2], estimate(x, settings), allow_pickle=False)
