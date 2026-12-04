import json
import math
import os
import signal
import sys
import time


def run():
    state = {"estimate": 0., "pending": False, "finished": False}
    deadline = time.monotonic()+25.

    def finish(value=None):
        if state["finished"]:
            return
        if value is not None and math.isfinite(float(value)):
            state["estimate"] = float(value)
        state["finished"] = True
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(json.dumps({"type": "result", "estimate": state["estimate"]},
                         allow_nan=False), flush=True)
        os._exit(0)

    def alarm(_signum, _frame):
        if state["finished"]:
            return
        if state["pending"] and time.monotonic() < deadline+1:
            signal.setitimer(signal.ITIMER_REAL, .05)
            return
        finish()

    def checkpoint(value):
        if math.isfinite(float(value)):
            state["estimate"] = float(value)

    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, 25.)
    try:
        import main as worker

        worker.checkpoint_handler = checkpoint
        worker.result_handler = finish
        worker.TIME_BUDGET = 23.
        original_query = worker.query

        def query(points):
            state["pending"] = True
            try:
                return original_query(points)
            finally:
                state["pending"] = False

        worker.query = query
        worker.main()
    except BaseException:
        finish()
    finish()


if __name__ == "__main__":
    run()
