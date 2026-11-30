#!/usr/bin/env python3
import json, sys
from pathlib import Path
from gre_reference import gre
obj=json.loads(Path(sys.argv[1]).read_text())
est, sd = gre(obj['x'], obj['y'])
Path(sys.argv[2]).write_text(json.dumps({'estimate': est}, allow_nan=False))
