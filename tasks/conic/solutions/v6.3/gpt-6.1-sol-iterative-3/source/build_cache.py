import io
import json
import argparse

import fast_start
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import scipy.linalg

import problem
import verify
import highs
import cones
import ipm
import polish
import preprocess
import solver


highs.core()
stream = io.BytesIO()
np.savez(stream, metadata_json=np.array(json.dumps({"schema_version": 1})), x=np.zeros(0))
stream.seek(0)
with np.load(stream, allow_pickle=False) as data:
    data["metadata_json"]
    data["x"]
