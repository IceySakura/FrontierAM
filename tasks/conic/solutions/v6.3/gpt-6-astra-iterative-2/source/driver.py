"""Low-startup-cost dispatch, with the general solver as the fallback."""
import argparse
import json
import os
import warnings
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    result = None
    problem = None
    if os.environ.get("CONIC_FAST_LP", "1") != "0":
        try:
            with np.load(args.input, allow_pickle=False) as data:
                meta = json.loads(str(data["metadata_json"]))
                if all(c["type"] in ("zero", "nonnegative") for c in meta["cones"]):
                    with data.zip.open("P_data.npy") as stream:
                        version = np.lib.format.read_magic(stream)
                        if version == (1, 0):
                            shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                        elif version == (2, 0):
                            shape, _, _ = np.lib.format.read_array_header_2_0(stream)
                        else:
                            from numpy.lib._format_impl import _read_array_header
                            shape, _, _ = _read_array_header(stream, version)
                    if shape == (0,):
                        from fastlp import LinearProblem
                        problem = LinearProblem(data, meta)
                        result = problem.solve()
        except Exception:
            if os.environ.get("CONIC_DEBUG"):
                import traceback
                traceback.print_exc()
    if result is None:
        if problem is None:
            from solver import main as general_main
            general_main()
            return
        try:
            from solver import Problem, optimize
            from scipy import sparse
            A = sparse.csc_matrix((problem.val, problem.ind, problem.ptr),
                                  shape=(problem.m, problem.n))
            A.sum_duplicates()
            A.eliminate_zeros()
            A.sort_indices()
            p = Problem(sparse.csc_matrix((problem.n, problem.n)), problem.q, A,
                        problem.b, problem.cones)
            result = optimize(p)
        except Exception:
            if os.environ.get("CONIC_DEBUG"):
                import traceback
                traceback.print_exc()
        if result is None:
            result = dict(status="unresolved")
    arrays = {key: result[key] for key in ("x", "s", "z") if key in result}
    arrays["metadata_json"] = np.array(json.dumps(dict(schema_version=1, status=result["status"]),
                                                  allow_nan=False))
    with open(args.output, "wb") as stream:
        np.savez(stream, **arrays)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
