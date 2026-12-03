#!/usr/bin/env python3
import json, sys
from pathlib import Path
from reference import estimate
obj = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps({'estimate': estimate(obj['x'], obj['y'])}, allow_nan=False))
