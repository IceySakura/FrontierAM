import argparse
import os
import sys

import numpy as np
import fast_start

from problem import Problem, save
from verify import check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {"status": "unresolved"}
    try:
        problem = Problem.load(args.input)
        original = problem
        kinds = {block["type"] for block in problem.cones}
        linear = kinds <= {"zero", "nonnegative"}
        restore = None
        if not linear:
            from preprocess import reduce
            problem, restore, early = reduce(problem)
            if early is not None:
                save(args.output, early)
                return 0
            kinds = {block["type"] for block in problem.cones}
            linear = kinds <= {"zero", "nonnegative"}
        if problem.n == 0 or problem.m == 0:
            zero = {"status": "solved", "x": np.zeros(problem.n),
                    "s": problem.b.copy(), "z": np.zeros(problem.m)}
            if check(problem, zero):
                result = zero
        if linear and result["status"] == "unresolved":
            import highs
            result = highs.solve(problem)
            if not check(problem, result):
                result = {"status": "unresolved"}
        if result["status"] == "unresolved" and not getattr(problem, "_ipm_tried", False):
            import ipm
            result = ipm.solve(problem)
        if restore is not None:
            result = restore(result)
        if not check(original, result):
            result = {"status": "unresolved"}
    except Exception as error:
        if os.environ.get("SOLVER_VERBOSE"):
            import traceback
            traceback.print_exc(file=sys.stderr)
    save(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
