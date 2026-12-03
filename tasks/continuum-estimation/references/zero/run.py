#!/usr/bin/env python3
import json, sys
from pathlib import Path
obj=json.loads(Path(sys.argv[1]).read_text())
x=list(map(float,obj['x'])); y=list(map(float,obj['y']))
order=sorted(range(len(x)), key=lambda j:x[j])
if len(order)<2: raise SystemExit('need at least two fidelities')
f,c=order[0],order[1]
xf,xc=x[f],x[c]; yf,yc=y[f],y[c]
est=(xf*yc-xc*yf)/(xf-xc)
Path(sys.argv[2]).write_text(json.dumps({'estimate':float(est)},allow_nan=False))
