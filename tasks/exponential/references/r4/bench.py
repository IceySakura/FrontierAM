"""Read only public FAMEXP2 inputs; single-thread, serial dev measurements.

Run under the pinned dev lease specified in SELECTION.md. Only reviewed
solvers with bounded stderr are supported. No queue or store writes.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shlex
import signal
import statistics
import subprocess
import time

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / ".runtime-exp3-public/data"
RAW = ROOT / "var/raw/exp3-r4"
PUBLIC = ROOT / "tasks/exponential/versions/v2/public/task/tools/run_local.py"
FEEDBACK = json.loads((DATA / "manifest.json").read_text())["cases"]
FEEDBACK_IDS = [c["id"] for c in FEEDBACK]
INPUTS = {p.stem: p for p in sorted(DATA.glob("*.npz"))}
SCREENS = {
    "controls": [k for k in INPUTS if k.startswith("control_")],
    "short": [
        "syn_diffusion2d_p4_k1", "syn_diffusion2d_p7_k16", "syn_diffusion2d_p10_k1",
        "syn_diffusion2d_b_p7_k1", "syn_diffusion3d_p10_k1",
        "standard_DIMACS10_fe_4elt2_p7_k16", "syn_heavytail_p4_k1",
        "syn_geometric_p10_k1",
    ],
    "stiff": ["syn_geometric_p10_k16", "syn_geometric_b_p10_k1",
              "syn_diffusion3d_p7_k16", "syn_diffusion2d_b_p10_k1"],
    "grids": [case for case in FEEDBACK_IDS if case.startswith("syn_diffusion")],
    "feedback": FEEDBACK_IDS,
    "all": sorted(INPUTS),
}


def probe():
    """Inspect mathematical properties for layout and cost screening only."""
    seen = set()
    print("files", len(INPUTS), "manifest", len(FEEDBACK_IDS))
    for case, path in INPUTS.items():
        if case.startswith("control_"):
            continue
        with np.load(path, allow_pickle=False) as z:
            n = int(z["shape"][0])
            t = float(z["t"])
            if (n, t) in seen:
                continue
            seen.add((n, t))
            p, j, x = z["indptr"], z["indices"], z["data"]
            lengths = np.diff(p.astype(np.int64))
            rows = np.repeat(np.arange(n), lengths)
            offsets = j - rows
            eta = t * np.bincount(rows, weights=abs(x), minlength=n).max()
            print(case, "n", n, "nnz", len(j), "eta %.4g" % eta, "width min/mode/max",
                  lengths.min(), np.bincount(lengths).argmax(), lengths.max(),
                  "DIA slots", np.count_nonzero(np.bincount(offsets + n)),
                  "t %.4g" % t, "y_ref", "y_ref" in z.files)


def lapack_flags():
    """The dev host need not have the grader's system LAPACK libraries."""
    import ctypes
    from importlib.metadata import distribution

    # Use the installed SciPy wheel's LP64 OpenBLAS if available. This
    # only maps the four Fortran symbol names; the r2 C file is unchanged.
    symbols = ("dstevd_", "dsteqr_", "dsyevd_", "dgemv_")
    if importlib.util.find_spec("scipy"):
        for path in distribution("scipy").files or ():
            if path.name.startswith("libscipy_openblas-") and path.name.endswith(".so"):
                library = path.locate().resolve()
                dll = ctypes.CDLL(str(library))
                if all(hasattr(dll, "scipy_" + name) for name in symbols):
                    print("Lanczos dev link: SciPy LP64 OpenBLAS", flush=True)
                    return [f"-D{name}=scipy_{name}" for name in symbols] + [
                        str(library), "-Wl,-rpath," + str(library.parent)]
    return ["-llapack", "-lopenblas"]


def build(members):
    RAW.mkdir(parents=True, exist_ok=True)
    builds = {
        "chebyshev-r2": ["gcc", "-std=c99", "-O3", "-march=x86-64-v3", "-ffp-contract=fast",
                         "../r2/chebyshev-r2/src/stream_chebyshev.c", "-lm"],
        "lanczos-phi": ["gcc", "-std=c99", "-O3", "-march=x86-64-v3", "-ffp-contract=fast",
                        "-Wl,-z,now", "../r2/lanczos-phi/src/stream_lanczos.c"],
        "rational": ["sh", "../r3/rational/build.sh"],
        "fused-cheb": ["sh", "fused-cheb/build.sh"],
    }
    for member in members:
        if member == "fused-cheb":
            for name in ("build.sh", "run.sh"):
                (HERE / member / name).chmod(0o755)
        if member == "lanczos-phi":
            builds[member].extend(lapack_flags() + ["-lm"])
        cmd = builds[member] + (["-o"] if builds[member][0] == "gcc" else []) + [str(RAW / member)]
        print("build", member, flush=True)
        subprocess.run(cmd, cwd=HERE, check=True, env={**os.environ, "TMPDIR": str(RAW)})


def load_public_api():
    spec = importlib.util.spec_from_file_location("exp_public_runner", PUBLIC)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def expire(_signum, _frame):
    raise TimeoutError("public child timed out")


def session(api, problem, command):
    """Use the public loader/checker and protocol, with no extra I/O threads."""
    data, header, b0, b1, ref = problem
    limit = 15 if data["requests"] == 1 else 150
    raw = []
    wire = api.wire
    result = {"status": "ok", "requests": data["requests"]}
    with subprocess.Popen(command, cwd=RAW, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0) as child:
        try:
            signal.setitimer(signal.ITIMER_REAL, 15)
            if wire._read_exact(child.stdout, len(wire.READY)) != wire.READY:
                raise ValueError("invalid READY")
            signal.setitimer(signal.ITIMER_REAL, limit)
            start = time.perf_counter()
            for block in header:
                wire._write_all(child.stdin, block)
            for v, w in zip(b0, b1):
                wire._write_all(child.stdin, np.asarray(v, dtype="<f8").tobytes())
                wire._write_all(child.stdin, np.asarray(w, dtype="<f8").tobytes())
                raw.append(wire._read_exact(child.stdout, data["n"] * 8))
            child.stdin.close()
            if child.stdout.read(1):
                raise ValueError("extra stdout")
            _, status, usage = os.wait4(child.pid, 0)
            end = time.perf_counter()
            child.returncode = os.waitstatus_to_exitcode(status)
            wall = end - start
            cpu = usage.ru_utime + usage.ru_stime
            rss = usage.ru_maxrss * 1024
            result.update(seconds=wall, cpu=cpu, rss=rss)
            if child.returncode:
                result["status"] = "exit %d" % child.returncode
            if max(cpu, wall) > limit or rss > 3 * 1024**3:
                result["status"] = "resource limit"
        except (OSError, ValueError) as exc:
            result["status"] = str(exc)
            if child.poll() is None:
                child.kill()  # only our own unresponsive solver child
                child.wait()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        trace = child.stderr.read().decode("utf8", errors="replace").strip()
        if trace:
            result["trace"] = trace
    errors = [api._check_output(np.frombuffer(out, dtype="<f8"), y, data["atol"], data["rtol"])
              for out, y in zip(raw, ref)]
    if not all(e["passed"] for e in errors) or len(errors) != len(ref):
        if result["status"] == "ok":
            result["status"] = "accuracy"
    if errors and all(e["scaled_error"] is not None for e in errors):
        result["scaled_max"] = max(e["scaled_error"] for e in errors)
        result["worst_request"] = 1 + int(np.argmax([e["scaled_error"] for e in errors]))
    return result


def test(args):
    api = load_public_api()
    signal.signal(signal.SIGALRM, expire)
    ids = list(dict.fromkeys(case for word in args.cases for case in SCREENS.get(word, [word])))
    commands = {}
    for text in args.cmd:
        name, cmd = text.split("=", 1)
        argv = shlex.split(cmd)
        if not argv or argv[0] not in ("fused-cheb", "chebyshev-r2", "lanczos-phi", "rational"):
            raise ValueError("unrecognized binary")
        commands[name] = [str(RAW / argv[0]), *argv[1:]]
    path = HERE / "results" / (args.label + ".json")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError("choose a new label: " + str(path))
    report = {
        "protocol": "FAMEXP2 local pinned public dev, wait4 (not sealed grader)",
        "cases": len(ids), "repeats": args.repeats, "commands": args.cmd,
        "sha256": {name: hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()
                   for name, cmd in commands.items()}, "rows": {},
    }
    for case in ids:
        data = api._load_case(INPUTS[case])
        row = {name: [] for name in commands}
        report["rows"][case] = row
        for repeat in range(args.repeats):
            for name in list(commands)[::1 if repeat % 2 == 0 else -1]:
                sample = session(api, data, commands[name])
                row[name].append(sample)
        print(case, *[f"{n} {statistics.median(s.get('seconds', 0) for s in samples):.6f}s "
                       f"err={max(s.get('scaled_max', -1) for s in samples):.4g} "
                       f"{','.join(set(s['status'] for s in samples))}"
                       for n, samples in row.items()], flush=True)
        path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    for name in commands:
        samples = [s for row in report["rows"].values() for s in row[name]]
        print(name, "valid", sum(s["status"] == "ok" for s in samples), "/", len(samples),
              "strict", sum(s["status"] == "ok" and s["scaled_max"] < .1 for s in samples),
              "max err", max(s.get("scaled_max", -1) for s in samples),
              "total child CPU", sum(s.get("cpu", 0) for s in samples), flush=True)


def main():
    if len(os.sched_getaffinity(0)) != 1 or os.nice(0) != 19:
        raise RuntimeError("requires the nice -n 19 pinned dev lease")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("probe")
    comp = subs.add_parser("build")
    comp.add_argument("members", nargs="+")
    run = subs.add_parser("run")
    run.add_argument("label")
    run.add_argument("cases", nargs="+")
    run.add_argument("--cmd", action="append", required=True, help="'label=binary [options]'")
    run.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if args.action == "probe":
        probe()
    elif args.action == "build":
        build(args.members)
    else:
        if not args.label.replace("-", "").replace("_", "").isalnum():
            parser.error("invalid label")
        test(args)
    us = resource.getrusage(resource.RUSAGE_CHILDREN)
    print("CPU with controller %.3fs" % (time.process_time() + us.ru_utime + us.ru_stime))


if __name__ == "__main__":
    main()
