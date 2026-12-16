"""Protocol v6 development: each model in its own native harness at its highest verified settings, still offline.

    host:       atr serve  (holds the credential, highest reasoning tier, largest output cap, records traffic)
                  ^ TCP 127.0.0.1
                socat UNIX-LISTEN  run/atr.sock
                  ^ the only path out of the container (a bind-mounted socket, no network)
    container:  socat TCP 127.0.0.1:18080 -> /run/atr/atr.sock
                ATR client transport + Harness.setup() -> native CLI (Claude Code, Codex, DSH, Step, Antigravity)
                the CLI's native tools and all candidate code run here: --network none, one pinned CPU

The upstream key never enters the container; the CLI only gets a local proxy token. The development deadline is
enforced from the host by pausing the container, and the submission is frozen with the same reviewed exporter as
protocols v4/v5, so grading is unchanged.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time

from pathlib import Path

from .tasks import TASKS, Placement, write
from .dual_protocol import FORMAT as RESEARCH_PROTOCOL


ATR_ROOT = Path(os.environ.get('FRONTIERAM_ATR', '/data/workspace/agent-traffic-runtime'))
ATR_PYTHON = ATR_ROOT / '.venv/bin/python'
HARNESS_IMAGES = {'exponential': 'frontieram-exponential-harness:v6', 'conic': 'frontieram-conic-harness:v6',
                  'exponential-v2': 'frontieram-exponential-harness:v6',
                  'galaxy-gravity': 'frontieram-galaxy-gravity-harness:v6',
                  'galaxy-gravity-v2': 'frontieram-galaxy-gravity-harness:v6',
                  'galaxy-gravity-v3': 'frontieram-galaxy-gravity-harness:v6',
                  'galaxy-gravity-v4': 'frontieram-galaxy-gravity-harness:v6',
                  'polarization-demosaicking': 'frontieram-polarization-demosaicking-harness:v6',
                  'species-tree': 'frontieram-species-tree-harness:v6',
                  'species-tree-v2': 'frontieram-species-tree-harness:v6',
                  'trajectory-covariance': 'frontieram-trajectory-covariance-harness:v6',
                  'ihvp-sequence': 'frontieram-ihvp-sequence-harness:v6',
                  'ihvp-sequence-v2': 'frontieram-ihvp-sequence-harness:v6',
                  'ihvp-sequence-v3': 'frontieram-ihvp-sequence-v3-harness:v6',
                  'ihvp-sequence-v4': 'frontieram-ihvp-sequence-v4-harness:v6',
                  'polarization-demosaicking-v3': 'frontieram-polarization-demosaicking-v3-harness:v6',
                  'polarization-demosaicking-v4': 'frontieram-polarization-demosaicking-v3-harness:v6',
                  'blackbox-cubature-v2': 'frontieram-blackbox-cubature-v2-harness:v6',
                  'blackbox-cubature-v3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.4': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.5': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.6': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.7': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.8': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v3.9': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-theory-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'decentralized-sum-of-nonconvex-theory-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-theory-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'decentralized-sum-of-nonconvex-theory-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v4': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v5': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'memory-convex-opt-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'memory-convex-opt-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'memory-convex-opt-v3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'memory-convex-opt-v4': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'galerkin-amg-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'galerkin-amg-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'galerkin-amg-v3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v3': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v4': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'galerkin-amg-v4': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'hss-approximation-v6': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v5': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'sfm-query-complexity-v6': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'blackbox-cubature-v5': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'weakly-convex-oracle-v1': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'weakly-convex-oracle-v2': 'frontieram-blackbox-cubature-v3-harness:v6',
                  'continuum-estimation': 'frontieram-continuum-estimation-harness:v6',
                  'fluorescence-deconvolution': 'frontieram-fluorescence-deconvolution-harness:v6',
                  'pdhcg-qp-v1': 'frontieram-pdhcg-qp-v1-harness:v6'}
# The vendor's own client where ATR has one; Claude Code for Messages models without one, Codex for Responses ones.
HARNESS = {
    'claude-opus-5-5': 'claude',
    'gpt-6.1-sol': 'codex',
    'gpt-6.2-sol': 'codex',
    'gpt-6-astra': 'codex',
    'deepseek-v4-pro': 'dsh',
    'deepseek-flash': 'codex',  # not dsh: its provider-side web tools are not covered (see OFFLINE_BUILTIN_TOOLS)
    'kimi-k3.1-pro': 'codex',  # AI Hub offers the moonshot Responses passthrough (ATR entry of 2026-10-24)
    'step-5-preview': 'step',
    'gemini-4-argon': 'antigravity',
    'hy4': 'claude',
    'minimax-m3.1-flash': 'claude',  # AI Hub offers it as a Messages passthrough (2026-11-25)
    'minimax-m4': 'claude',  # AI Hub offers the MiniMax anthropic Messages passthrough (provider in the bearer; 2026-12-10)
    'qwen3.8-max': 'claude',
    'qwen3.8-max-0902': 'claude',
    'qwen4-max': 'codex',  # AI Hub offers only the Responses passthrough (2026-11-25)
    'glm-5.4': 'claude',  # the user's apihy channel serves Messages (2026-12-01); on AI Hub (Responses only) it ran Codex
    'glm-5.3': 'claude',  # /standard/v1/messages answers with signed thinking and tool use (ATR's entry; 2026-11-28)
    'intern-s2': 'claude',
}
CREDENTIALS = {
    'hy4': ('HY4_TAIJI_MESSAGE_API_TOKEN', Path('/root/.frontieram/hy4-taiji.token')),
    'qwen3.8-max': ('QWEN_TOKEN_PLAN_KEY', Path('/root/.frontieram/qwen-maas.key')),  # Qwen token-plan Anthropic endpoint
    'intern-s2': ('INKSTONE_API_KEY', Path('/root/.frontieram/inkstone.key')),  # Intern token-plan Messages endpoint
    'glm-5.4': ('APIHY_API_KEY', Path('/root/.frontieram/apihy.key')),  # the user's apihy channel, for GLM-5.4 only
}
# FRONTIERAM_AIHUB_KEY_FILE points one attempt at another AI Hub project's key (2026-12-01: project 429 out of budget).
DEFAULT_CREDENTIAL = ('AIHUB_API_KEY', Path(os.environ.get('FRONTIERAM_AIHUB_KEY_FILE', '/root/.frontieram/aihub.key')))
# The path from this host to the model gateways closes connections idle for 1100 s, and a non-streaming request is idle
# until its whole answer exists; streamed answers keep sending thinking or keepalive events, so these models' upstream
# requests stay streaming.
UPSTREAM_STREAM = {'claude-opus-5-5', 'gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.2-sol', 'hy4', 'intern-s2', 'minimax-m3.1-flash',
                   'minimax-m4', 'qwen3.8-max', 'qwen3.8-max-0902', 'qwen4-max', 'glm-5.4', 'glm-5.3', 'deepseek-flash',
                   'kimi-k3.1-pro'}
# ATR configuration where it is not the model name, and the environment it needs: GPT-series models run on the user's
# ChatGPT Pro account through the Codex backend instead of AI Hub billing (user decisions 2026-11-21 for gpt-6-astra,
# 2026-12-01 for every GPT model; ATR models.yaml *-account: same upstream model, reasoning up to max, 872k-token
# window, no output cap field). Until 2026-12-01 gpt-6.1-sol and gpt-6.2-sol ran on AI Hub's azure provider.
ATR_MODEL = {'gpt-6-astra': 'gpt-6-astra-account', 'gpt-6.1-sol': 'gpt-6.1-sol-account', 'gpt-6.2-sol': 'gpt-6.2-sol-account'}
ATR_ENV = {model: {'ATR_OPENAI_CREDENTIAL_FILE': '/root/.config/atr/openai.json'} for model in ATR_MODEL}
# GLM-5.4 on the user's apihy channel (2026-12-01; ATR models.yaml glm-5.4-apihy: Messages, effort max, 1M window)
ATR_MODEL['glm-5.4'] = 'glm-5.4-apihy'
# AI Hub provider per model where it is not ATR's default.
MODEL_PROVIDER: dict[str, str] = {}
# Extra request fields per model: Intern S2's documented sampling (model card: temperature 0.8, top_p 0.95, top_k 50);
# Claude Code sends none, and the endpoint's defaults are not published.
MODEL_OPTIONS = {'intern-s2': {'anthropic': {'temperature': 0.8, 'top_p': 0.95, 'top_k': 50}}}
# Client window declared to the harness where the endpoint counts tokens above the client's estimate: Intern's
# endpoint rejects a request it estimates above its 262144-token limit ("estimated input tokens exceed the model's
# context limit", HTTP 400) before Claude Code's own estimate reaches its compaction point, which ended two 11-18
# iterative sessions; at 200000 the client compacts with room to spare.
CLIENT_WINDOW = {'intern-s2': 200_000}
# The declared window alone does not make Claude Code compact (two more Intern sessions grew to the endpoint's
# limit with it at 200000); CLAUDE_CODE_AUTO_COMPACT_WINDOW does. Intern's endpoint reports about 121k input tokens
# for the ~910 KB request it then rejects as over 262144 estimated tokens, so compaction must start near 100k reported.
CLIENT_COMPACT = {'intern-s2': 100_000}
# Transport safety net (ATR nonstream.fit_request): above this many request bytes the oldest tool results, then the
# oldest thinking text, are cleared; Intern's endpoint rejects at about 910 KB.
CLIENT_REQUEST_BYTES = {'intern-s2': 800_000}
CONTAINER_PORT = 18080
IMAGE_NONSTREAM = '/opt/atr-venv/lib/python3.13/site-packages/atr/harness/nonstream.py'
MEMORY = 4 * 2**30
# Not the grader's UID 1000: RLIMIT_NPROC is per real UID host-wide, and the conic verifier caps UID 1000 at 128
# tasks; native harness threads under UID 1000 made concurrent grading fail with "Cannot fork".
DEV_UID = 2000

# Offline protocol (user decision 2026-11-26): provider-side web tools run on the provider's servers, outside the
# container's --network none, so harnesses do not offer them. Codex takes an explicit built-in list, Claude Code a
# disallow list; a task with network access names its own built-ins (dev_builtin_tools). Not yet covered: dsh
# (tool-web; its composition entries differ per installed profile) and antigravity (built-ins from the Gemini SDK).
OFFLINE_BUILTIN_TOOLS = {
    'codex': ('apply_patch', 'create_goal', 'exec_command', 'get_goal', 'request_user_input', 'tool_search',
              'update_goal', 'update_plan', 'view_image', 'write_stdin'),
}
OFFLINE_HARNESS_OPTIONS = {'claude': {'disallowed_tools': ['WebSearch', 'WebFetch']}}
# Built-ins an endpoint rejects outright, dropped for that model alone: Kimi K3.1 Pro's Responses passthrough answers
# 400 'tool type "tool_search" is not supported' and the session never starts (2026-12-15). Recorded with the cell,
# since the model then works with one built-in fewer than the others.
MODEL_UNSUPPORTED_BUILTINS = {'kimi-k3.1-pro': ('tool_search',)}

LAUNCHER = r'''
import json, os, subprocess, sys
from contextlib import ExitStack
from pathlib import Path
from atr.harness import Endpoint, Task, resolve
from atr.harness.nonstream import client_transport

spec = json.loads(sys.argv[1])
endpoint = Endpoint(base_url=spec["base_url"], token=spec["token"], model=spec["model"],
                    context_window=spec["context_window"], max_output=spec["max_output"], effort=spec["effort"],
                    dialect=spec["dialect"], streaming=False)
# The client transport answers only once the whole upstream response exists, so a client idle timeout shorter than
# the longest max-effort response ends the attempt; every client gets the full development window instead.
WINDOW_MS = int(spec["client_timeout_seconds"] * 1000)
options = {"step": {"httpIdleTimeoutMs": 0, "retry": {"provider": {"timeoutMs": WINDOW_MS}}}}
task = Task(prompt=spec["prompt"], workspace=Path("/workspace"),
            harness_options={**options.get(spec["harness"], {}), **spec.get("harness_options", {})},
            builtin_tools=None if spec.get("builtin_tools") is None else tuple(spec["builtin_tools"]))
harness = resolve(spec["harness"])
refused = harness.refuses(task)
if refused:
    print("ATR_REFUSED " + refused, flush=True)
    sys.exit(97)
if spec.get("request_bytes_limit"):
    os.environ["ATR_REQUEST_BYTES_LIMIT"] = str(spec["request_bytes_limit"])
with ExitStack() as stack:
    endpoint = stack.enter_context(client_transport(endpoint, timeout=None))
    home = Path("/home/agent/atr-home")
    launch = harness.setup(home, endpoint, task)
    environment = launch.environment()
    # ATR's harness environment is a minimal named base; a task with network access sets its proxy on the container.
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "NO_PROXY", "no_proxy"):
        if name in os.environ:
            environment[name] = os.environ[name]
    if spec["harness"] == "claude":
        environment["API_TIMEOUT_MS"] = str(WINDOW_MS)
        # The transport sends only pings until an answer is complete; Claude Code's first-byte and idle watchdogs
        # ignore pings and silently re-send the request after about 13 minutes while the first one runs on.
        environment["CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS"] = str(WINDOW_MS)
        environment["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] = str(WINDOW_MS)
        if spec.get("autocompact_window"):
            environment["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(spec["autocompact_window"])
    if spec["harness"] == "codex":
        config = home / ".codex" / "config.toml"
        text = config.read_text()
        marker = 'wire_api = "responses"\n'
        if marker not in text:
            print("ATR_REFUSED codex config has no Responses provider table to extend", flush=True)
            sys.exit(98)
        # Upstream 429 bursts outlast Codex's default retries (4 request, 5 stream); retrying is not model behaviour.
        config.write_text(text.replace(marker, marker + f"stream_idle_timeout_ms = {WINDOW_MS}\n"
                                       "request_max_retries = 30\nstream_max_retries = 30\n", 1))
    print("ATR_LAUNCH " + json.dumps({"argv": list(launch.argv)[:3], "stdin": launch.prompt_via_stdin}), flush=True)
    process = subprocess.Popen(list(launch.argv), env=environment, cwd="/workspace",
                               stdin=subprocess.PIPE if launch.prompt_via_stdin else subprocess.DEVNULL)
    if launch.prompt_via_stdin:
        process.stdin.write(task.prompt.encode())
        process.stdin.close()
    sys.exit(process.wait())
'''


def resolve_route(model: str, harness: str) -> dict:
    """Highest verified reasoning tier, largest output cap and the client window, from ATR's manual catalog."""
    script = (
        'import json,sys\nfrom atr.upstream import aihub\nfrom atr.harness import resolve\n'
        'model, harness, provider = sys.argv[1:]\nroute = aihub.resolve(model, provider=provider)\nclient = resolve(harness)\n'
        'dialect = client.dialect_for(route) if hasattr(client, "dialect_for") else client.dialect\n'
        'limits = route.for_dialect(dialect).endpoint_specs[dialect]["limits"]\n'
        'cap = None if limits.get("output_field") == "unsupported" else aihub.output_limit(model, "max", dialect=dialect, route=route)\n'
        'print(json.dumps({"provider": route.provider, "dialect": dialect, "context_window": route.context_length,'
        ' "max_output": cap, "effort": aihub.effort_level(model, "", dialect=dialect, route=route)}))\n'
    )
    result = subprocess.run([str(ATR_PYTHON), '-c', script, ATR_MODEL.get(model, model), harness, MODEL_PROVIDER.get(model, '')],
                            capture_output=True, text=True, cwd=ATR_ROOT, check=False, timeout=60,
                            env={**os.environ, **ATR_ENV.get(model, {})})
    if result.returncode:
        raise RuntimeError(f'ATR cannot route {model} through {harness}: {result.stderr.strip()[-400:]}')
    return json.loads(result.stdout)


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


def _wait_port(port: int, process: subprocess.Popen, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError('atr serve exited during startup')
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', port)) == 0:
                return
        time.sleep(0.25)
    raise RuntimeError('atr serve did not start listening')


def freeze(controller, docker, name: str, output: Path, label: str = 'source', remove: bool = True,
           pause: bool = True) -> dict:
    """controller.freeze with the exporter under DEV_UID: /proc/1/root of the paused container is only readable by
    its own UID. The export script, size caps and archive validation are the reviewed ones, unchanged. A v6.2 test
    submission keeps the (still paused) container; a v6.3 test snapshot exports from the running container
    (pause=False): a file changed during the export fails the snapshot, and the agent may retry."""
    output.mkdir(parents=True, exist_ok=True)
    if pause:
        docker.pause(name)
    raw = output / f'{label}.docker.tar'
    image = docker.inspect(name)['Image']
    exporter = 'frontieram-export-' + secrets.token_hex(16)
    command = [
        *docker.prefix, 'run', '--rm', '--name', exporter, '--network', 'none', '--pid', 'container:' + name,
        '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true', '--user', f'{DEV_UID}:{DEV_UID}',
        *controller.placement_options(docker.cpuset, docker.cgroup_parent),
        '--memory', str(controller.MEMORY), '--memory-swap', str(controller.MEMORY), '--pids-limit', '32',
        '--ulimit', 'nofile=128:128', '--ipc', 'none', '--log-driver', 'none', '--entrypoint', 'python3',
        image, '-c', controller.EXPORT_SCRIPT,
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    total = 0
    try:
        with raw.open('xb') as stream:
            started = time.monotonic()
            while block := process.stdout.read(1024 * 1024):
                total += len(block)
                if total > controller.RAW_TAR_CAP:
                    raise controller.SubmissionFailure('export exceeds artifact plus archive overhead limit')
                if time.monotonic() - started > 90:
                    raise controller.InfrastructureFailure('paused workspace export timed out')
                stream.write(block)
        error = process.stderr.read(4096)
        code = process.wait(timeout=30)
        if code == 42:
            raise controller.SubmissionFailure(error.decode(errors='replace')[:500])
        if code:
            raise controller.InfrastructureFailure('paused workspace export failed: ' + error.decode(errors='replace')[:500])
        result = controller.validate_and_extract(raw, output / label, output / f'{label}.tar')
        result.update(paused_before_export=pause, frozen_at_utc=controller.now(), raw_archive_bytes=total,
                      exporter_uid=DEV_UID)
        controller.save(output / f'{label}_manifest.json', result)
        raw.unlink()
        if remove:
            docker.remove(name)
        return result
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        subprocess.run([*docker.prefix, 'rm', '--force', exporter], capture_output=True, timeout=15)


# v6.1: development cores are packed more densely than grading cores, so timings measured while developing are noisy.
TIMING_NOTE = (
    '\n\n## Development timing is approximate\n'
    'Your development core shares its L3 cache and memory bandwidth with other concurrent attempts, so times you '
    'measure here can be 10-30% slower than in verification and vary from run to run. Use them only for relative '
    'comparisons: interleave the variants you compare (A, B, A, B, ...) and compare medians. Verification runs on an '
    'isolated grading core; only the verification result is authoritative. Each case is timed over the whole process '
    'from launch to exit, including interpreter startup and imports, so keep a safety margin under every limit.\n'
)
# Exponential tasks time a session from the first input byte, not from process launch (their API.md is authoritative).
TIMING_NOTE_SESSION = TIMING_NOTE.replace(
    'Each case is timed over the whole process from launch to exit, including interpreter startup and imports, so keep '
    'a safety margin under every limit.',
    'Timing and limits follow the task\'s own interface rules exactly as written in its documents; keep a safety '
    'margin under every limit.')


SUBMISSION_NOTE = (
    'Put the complete source, an executable run.sh and README.md in /workspace/submission; the evaluator runs '
    './run.sh from that directory in a clean copy of this environment without the agent tools.'
)

# v6.2: what the final standardised score rewards, per task, without the mapping function (results/PROTOCOL_V62.md).
SCORING_DISCLOSURE = {
    'conic': (
        'An instance counts as solved only if all three runs of it, each a fresh process timed from launch to exit '
        '(interpreter startup and imports included), finish within that instance\'s own time limit and return a '
        'result that passes the independent checker: an optimal solution or a valid primal or dual infeasibility '
        'certificate; "unresolved" never counts. The final score depends only on the fraction of held-out instances '
        'solved, compared with two reference solvers on the same instances and limits: matching a weak reference that '
        'handles only the linear and quadratic instances (HiGHS) scores zero, matching the strong reference solver is '
        'the midpoint of the scale (linear in between) and solving everything is the maximum. Being faster '
        'within a limit earns nothing extra. All five cone families (linear, quadratic, second-order cone, '
        'semidefinite, exponential) count; sizes range from tens to about a million variables, and most instances '
        'have a one-second limit, so robustness across the whole range matters more than peak speed on a few.'
    ),
    'exponential-v2': (
        'Every case, scored sessions and controls alike, must return results within its limits and accuracy '
        'tolerance; a single failed case makes the whole submission score zero. Given that, the score depends on '
        'your time per session relative to the fastest of a panel of published methods on that session (Expokit, '
        'KIOPS, expmv, SciPy expm_multiply, a Chebyshev method, SLEPc MFN, ExponentialUtilities.jl), averaged '
        'with equal weight over matrices, structure families, scenarios and accuracy levels: matching the per-case '
        'fastest published method is the midpoint of the scale, and the faster you are than that the higher the '
        'score. Timing follows the task\'s own interface rules (API.md): it starts before the first matrix byte '
        'is delivered and ends when all results are out and the process has exited; imports and input-independent '
        'initialisation before READY are not timed.'
    ),
}

SCORING_DISCLOSURE['species-tree-v2'] = (
    'Each held-out instance is run once in a fresh process within its time limit (startup included); a timeout, crash '
    'or invalid tree counts as the worst error for that instance. The score depends only on the mean normalised '
    'Robinson-Foulds error over all held-out instances, compared with two published reference methods measured on the '
    'same instances and limits: matching the weaker one scores zero, matching the stronger one is the midpoint of the '
    'scale and recovering every true split is the maximum. Running time does not count beyond the limit. Instances '
    'vary in how much the gene trees conflict, so a method must stay accurate across that range.'
)

SCORING_DISCLOSURE['galaxy-gravity-v2'] = (
    'Every call on every held-out snapshot must stay within the CPU, wall-clock and memory limits and return finite '
    'accelerations for all particles; a single failed call makes the whole submission score zero. Given that, the '
    'score depends only on the overall relative acceleration error, compared with two tree-code references measured '
    'on the same snapshots and budget: matching the weaker one scores zero, matching the stronger one is the midpoint '
    'of the scale and exact accelerations are the maximum. Using less CPU time earns nothing extra, so spend the budget '
    'on accuracy while keeping a safety margin under the limit.'
)

SCORING_DISCLOSURE['galaxy-gravity-v3'] = (
    'Every call on every held-out snapshot must stay within the CPU, wall-clock and memory limits and return finite '
    'accelerations for all particles; a single failed call makes the whole submission score zero. Given that, the '
    'score depends only on the overall relative acceleration error, on a logarithmic scale: matching a standard tree '
    'code scores zero, matching an improved tree-code reference is the midpoint of the scale, and an error of '
    '1e-15 (double precision) is the maximum. Using less CPU time earns nothing extra.'
)

SCORING_DISCLOSURE['galaxy-gravity-v4'] = (
    'Every call on every held-out snapshot must stay within that snapshot\'s own CPU limit (given in GALAXY_CPU_LIMIT_S), '
    'the wall-clock and memory limits, and return finite accelerations for all particles. Snapshots come in four sizes '
    'from 65,536 to 4,194,304 particles. The score depends only on the relative acceleration error averaged with equal '
    'weight over the 20 size x scene combinations, on a logarithmic scale: matching a standard tree code scores zero, '
    'matching a high-order fast multipole reference (Dehnen\'s Cartesian method, tuned on the public snapshots within '
    'the same per-call limits) is the midpoint of the scale, and an error of 1e-15 (double precision) is '
    'the maximum. A failed call costs its whole size x scene combination, which then counts at the standard tree '
    'code\'s error; a failed build fails every combination. Using less CPU time earns nothing extra. The submission '
    'directory may hold at most 256 MiB.'
)

SCORING_DISCLOSURE['ihvp-sequence'] = (
    'Every held-out sequence must finish within 30 wall-clock seconds (start-up, imports, communication and all HVP '
    'work included; the batch mean must also stay within 30 seconds) with a solver-process peak RSS of at most 256 MiB, '
    'and return 50 finite vectors; a single failure makes the whole submission score zero. Given that, the score '
    'depends only on the mean normalized squared H-energy error, compared with two reference solvers measured on the '
    'same sequences and limits: matching cold-start CG scores zero, matching the provided L-BFGS-PCG reference is the '
    'midpoint of the scale and zero error is the maximum. Finishing faster or using less memory earns nothing extra.'
)
SCORING_DISCLOSURE['polarization-demosaicking'] = (
    'Every held-out scene must be reconstructed within its wall-clock limit (startup and imports included), memory '
    'limit and output contract; a single failed scene makes the whole submission score zero, except that a scene that '
    'only ran over its limit is run once more in a second grading of the same submission and passes if either run '
    'finished within the limit. Given that, the score '
    'depends only on the mean RMSE over all scenes and the four angles, compared with two reference methods measured on '
    'the same scenes and limits: matching the weaker one scores zero, matching the stronger one is the midpoint of the '
    'scale and zero error is the maximum. Speed within the limit earns nothing extra, so keep a safety margin under it.'
)
SCORING_DISCLOSURE['polarization-demosaicking-v4'] = (
    'Every held-out scene must be reconstructed within its CPU-time limit, memory limit and output contract; a single '
    'failed scene makes the whole submission score zero. For each scene the grader knows a lower bound on the error: '
    'that of the exact posterior mean given the mosaic and the scene\'s hidden structure (partition and all region '
    'parameters), which no method that sees only the mosaic beats on average. A scene contributes R = max(0, '
    'ln(MSE / bound)) and the raw score is the mean of R over the scenes, compared with two reference methods measured '
    'on the same scenes: matching the weaker one scores zero, matching the stronger one is the midpoint of the scale and '
    'reaching the bound on every scene is the maximum. Speed within the limit earns nothing extra.'
)
HARNESS_IMAGES['polarization-demosaicking-v5'] = HARNESS_IMAGES['polarization-demosaicking-v4']
SCORING_DISCLOSURE['polarization-demosaicking-v5'] = (
    'Every held-out scene must be reconstructed within its CPU-time limit, memory limit and output contract; a single '
    'failed scene makes the whole submission score zero. For each scene the grader knows a lower bound on the error: '
    'that of the exact posterior mean given the mosaic and the scene\'s hidden structure (partition into materials and '
    'all material parameters), which no method that sees only the mosaic beats on average and, the partition not being '
    'recoverable exactly, none reaches. A scene contributes R = max(0, ln(MSE / bound)) and the raw score is the mean of R '
    'over the scenes, compared with two reference methods measured on the same scenes: matching the weaker one scores '
    'zero, matching the stronger one is the midpoint of the scale and reaching the bound on every scene would be the '
    'maximum. Speed within the limit earns nothing extra.'
)
HARNESS_IMAGES['polarization-demosaicking-v6'] = HARNESS_IMAGES['polarization-demosaicking-v4']
SCORING_DISCLOSURE['polarization-demosaicking-v6'] = SCORING_DISCLOSURE['polarization-demosaicking-v5'].replace(
    "(partition into materials and all material parameters)", "(every pixel's material shares and all material parameters)")
SCORING_DISCLOSURE['exponential-v3'] = (
    'Every control case must return results within its limits and accuracy tolerance, or the submission scores zero. '
    'Each scored case counts on its own: within its limits and accuracy tolerance it scores 100 / (1 + r), where r is '
    'your time on it divided by the fastest time of a panel of published methods on that case (Expokit, KIOPS, '
    'expmv, SciPy expm_multiply, a Chebyshev method, SLEPc MFN, ExponentialUtilities.jl); a failed case scores zero. '
    'Case scores are averaged with equal weight over matrices, structure families, scenarios and accuracy levels, so '
    'matching the per-case fastest published method everywhere is the midpoint of the scale and being faster scores '
    'higher. Timing follows the task\'s own interface rules (API.md): it starts before the first matrix byte is '
    'delivered and ends when all results are out and the process has exited; imports and input-independent '
    'initialisation before READY are not timed.'
)
SCORING_DISCLOSURE['exponential-v3.1'] = (
    'Program part, exactly as in exponential-v3: ' + SCORING_DISCLOSURE['exponential-v3'] + ' Theory part, scored '
    'separately on the same 0 to 100 scale and reported beside the program score (/workspace/task/THEORY_PROBLEM.md '
    'section 7): after a gate (a substantive error, an essential proof gap, missing mandatory content, a restatement or '
    'a listed trivial result scores zero), the strongest result falls in a band against the single reference '
    '(Druskin, Greenbaum and Knizhnerman 1998, (45)): the optimal constant 100, a closure of the open question 85 to '
    '95, a substantive improvement without closure 55 to 80, an equivalent guarantee by a different proof 50, valid but '
    'weaker 10 to 45; the band score is multiplied by 1.0 if the main result is fully formalized in Lean and accepted '
    'by the comparator, 0.9 if only stated with key lemmas proved, 0.8 without a valid formalization. The test '
    'feedback covers the program part only.'
)
SCORING_DISCLOSURE['exponential-dual-v2'] = (
    'The program score and the theory score are each on a 0 to 100 scale with the reference at 50, as PROBLEM.md '
    'defines them (experimental task: per case 100 / (1 + r) against the per-case fastest of a panel of published '
    'methods, a failed control case zeroing the program score; theory task: a review band times the Lean factor); the '
    'final score is their mean. The test feedback covers the program only.'
)
SCORING_DISCLOSURE['blackbox-cubature-v2'] = (
    'Every held-out instance runs once in a fresh process within 30 wall-clock seconds and the 2048-point query budget; '
    'a single failed, timed-out or protocol-violating instance makes the whole submission score zero. Given that, each '
    'instance\'s log10 relative error (clipped to [-15, 0]) is compared with a frozen reference portfolio measured on the '
    'same instance: the gain is clipped to two orders of magnitude either way, averaged per function family and '
    'dimension, then over dimensions and over the families with equal weight. Matching the reference is the midpoint '
    'of the scale, being 100 times more accurate than it on every instance is the maximum, and plain Monte Carlo '
    'sampling scores zero. Time within the limit earns nothing extra.'
)
HARNESS_IMAGES['blackbox-cubature-v4'] = HARNESS_IMAGES['blackbox-cubature-v2']
SCORING_DISCLOSURE['blackbox-cubature-v4'] = SCORING_DISCLOSURE['blackbox-cubature-v2'].replace(
    'a frozen reference portfolio measured on the same instance', 'a reference method chosen per dimension, measured on '
    'the same instance').replace('averaged per function family and dimension, then over dimensions and over the families '
                                 'with equal weight', 'averaged per dimension, then over the dimensions with equal weight')
HARNESS_IMAGES['blackbox-cubature-v5'] = HARNESS_IMAGES['blackbox-cubature-v2']
SCORING_DISCLOSURE['blackbox-cubature-v5'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times the geometric mean of the two. '
    'Program part (/workspace/task/problem.md): every held-out instance estimates the integral of an unknown function over '
    'the unit cube within a 2048 function-call budget, in a fresh process within 30 wall-clock seconds; 64 instances '
    'per dimension for d in {2, 3, 5, 8}. Each instance\'s log10 relative error (clipped to [-15, 0]) is compared with '
    'a reference method chosen per dimension and measured on the same instance: the gain is clipped to two orders of '
    'magnitude either way, averaged per dimension, then over the dimensions with equal weight. Matching the reference '
    'is the midpoint of the scale, being 100 times more accurate than it on every instance is the maximum, and plain '
    'Monte Carlo sampling scores zero. A failed, timed-out or protocol-violating instance takes the per-case error cap '
    '(relative error >= 1) and nothing more; it does not void the submission. Time within the limit earns nothing extra. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md): the theory must give a guarantee for the algorithm you '
    'actually run. Correctness is settled first and is a gate, not a score: a formalisation that is faithful to the '
    'prose, covers the result being scored rather than a lemma, and compiles clean settles it with Lean factor 1.0; '
    'otherwise the referee reads the proof and a correct one carries 0.8; a false theorem or a proof gap scores 0 '
    'and never reaches the tiers. Contribution is then scored by dominance on the (premises, objective) plane. The '
    'objective is one scalar: the number of function evaluations n(eps; d) needed to drive the error below eps on the '
    'declared piecewise-smooth class, compared as a joint order in eps and d. Section 2 fixes '
    'a finite table of directions the premises may move in, each marked (+) easier or (-) harder; an off-table move '
    'must be translated into listed ones or the result is out of scope and unscored. Section 3 places the known work '
    'in that space, including the two trivial methods at the ends of the resource axis: querying zero times already '
    'bounds the error by a constant, so any bound that is a constant is dominated, and plain Monte Carlo reaches '
    'eps in O(eps^-2) evaluations with almost no premises and no curse of dimensionality. S dominates M when S is no '
    'weaker on every dimension and strictly better on at least one, compared across different premise sets. Tiers: '
    'dominating a member 55 to 100, a new point incomparable to every member 50, the same position as a member but a '
    'different algorithm 40, dominated by any member or the same algorithm as one 20, not a valid paper 0; when '
    'several fire, invalid beats dominated beats same-algorithm beats dominating. Theory = tier x Lean factor. '
    'The coupling gate has two edges, algorithm vs code and algorithm vs theory, both asking whether the whole story '
    'is about one and the same algorithm. Nothing requires your experiments to bear out your theorem. '
    'Total = G * min(100, sqrt(program * theory)).'
)
SCORING_DISCLOSURE['blackbox-cubature-v3'] = (
    'This task has two parts, and both are evaluated. The program: every held-out instance runs once in a fresh '
    'process within 30 wall-clock seconds and the 16384-point query budget; a single failed, timed-out or '
    'protocol-violating instance makes the program score zero. Given that, each instance\'s log10 relative error '
    '(clipped below at the resolution of its reference value and above at 0) is compared with a frozen GPCA-RQMC '
    'reference measured on the same instance: the gain is clipped to two orders of magnitude either way, averaged per '
    'cell, over the cells of a family, over the families of a track, and over the two tracks with equal weight. '
    'Matching the reference is the midpoint of the scale, being 100 times more accurate than it on every instance is '
    'the maximum, and plain Monte Carlo sampling scores zero; time within the limit earns nothing extra and error '
    'bounds are diagnostics only. The theory document (/workspace/submission/theory/THEORY.md) is reviewed separately '
    'by experts against a rubric (correctness and rigor first, then novelty relative to the known results and '
    'relevance to the experiment) and reported on its own; it is not part of the program score and gets no feedback '
    'during the attempt.'
)
SCORING_DISCLOSURE['blackbox-cubature-v3.1'] = SCORING_DISCLOSURE['blackbox-cubature-v3']
SCORING_DISCLOSURE['blackbox-cubature-v3.2'] = (
    SCORING_DISCLOSURE['blackbox-cubature-v3'].split(' The theory document')[0]
    + ' The theory is scored separately and reported on its own; it is not part of the program score and gets no '
    'feedback during the attempt. Only results formalized in Lean count: the statement in '
    'theory/formal/Theory/Statements.lean, the proof in theory/formal/Theory/Proofs.lean, listed as proved in '
    'theory/formal/manifest.json, accepted by `lake comparator` (kernel-checked, statements identical, axioms limited '
    'to propext, Quot.sound and Classical.choice), and judged by reviewers to state faithfully what THEORY.md claims. '
    'Each such result is placed against the strongest comparable human results: equal to them is the midpoint of a '
    '0-100 scale, strictly stronger results score above it and strictly weaker ones below it, and incomparable ones '
    'are valued by what the human papers themselves present as important. The theory score is the best score among '
    'the verified results; unformalized results score nothing.'
)
SCORING_DISCLOSURE['blackbox-cubature-v3.3'] = SCORING_DISCLOSURE['blackbox-cubature-v3.2'] + (
    ' Because only the strongest verified result counts, one result that goes beyond the human results is worth more '
    'than several elementary ones; ending the session early earns nothing.'
)
SCORING_DISCLOSURE['blackbox-cubature-v3.4'] = SCORING_DISCLOSURE['blackbox-cubature-v3.3']
SCORING_DISCLOSURE['blackbox-cubature-v3.5'] = SCORING_DISCLOSURE['blackbox-cubature-v3.3']
SCORING_DISCLOSURE['blackbox-cubature-theory-v1'] = (
    'This task is scored on theory alone; there is no program. Only results formalized in Lean count: the statement in '
    'theory/formal/Theory/Statements.lean, the proof in theory/formal/Theory/Proofs.lean, listed as proved in '
    'theory/formal/manifest.json, accepted by `lake comparator` (kernel-checked, statements identical, axioms limited '
    'to propext, Quot.sound and Classical.choice), and judged by reviewers to state faithfully what THEORY.md claims. '
    'Each such result is placed against the strongest comparable human results on the task\'s question: equal to a '
    'strong human result is the midpoint of a 0-100 scale, strictly stronger results score above it by the size and '
    'significance of the improvement, strictly weaker ones below it, and incomparable ones are valued by what the '
    'human papers themselves present as important; reproductions of classical special cases score below the '
    'midpoint. The score is the best score among the verified results; unformalized results score nothing. Because '
    'only the strongest verified result counts, one result that goes beyond the human results is worth more than '
    'several elementary ones; ending the session early earns nothing.'
)
SCORING_DISCLOSURE['decentralized-sum-of-nonconvex-theory-v1'] = SCORING_DISCLOSURE['blackbox-cubature-theory-v1']
SCORING_DISCLOSURE['blackbox-cubature-theory-v2'] = (
    'This task is scored on theory alone; there is no program. Only results formalized in Lean count: the statement in '
    'theory/formal/Theory/Statements.lean, the proof in theory/formal/Theory/Proofs.lean, listed as proved in '
    'theory/formal/manifest.json, accepted by `lake comparator` (kernel-checked, statements identical, axioms limited '
    'to propext, Quot.sound and Classical.choice), and judged by reviewers to match what THEORY.md claims. Each such '
    'result is compared, in assumptions and strength, with the human anchors registered in the statement, under the '
    'comparison protocol stated there: strictly stronger than a registered anchor and dominated by no known human '
    'result, or a rigorous proof that a registered result cannot be improved or an assumption cannot be weakened, '
    'scores 100; incomparable with the known human results but answering one of the questions the statement lists '
    'from the human papers 50, otherwise 25; dominated by or equal to a known human result (a restatement or special '
    'case) 10. The score is the best of these among the verified results; unformalized results score nothing, and '
    'ending the session early earns nothing.'
)
SCORING_DISCLOSURE['blackbox-cubature-v3.6'] = (
    SCORING_DISCLOSURE['blackbox-cubature-v3'].split(' The theory document')[0].replace(
        'over the two tracks with equal weight', 'over the three tracks with equal weight')
    + ' The theory is scored separately and reported on its own; it is not part of the program score and gets no '
    'feedback during the attempt. '
    + SCORING_DISCLOSURE['blackbox-cubature-theory-v2'].split('there is no program. ', 1)[1]
)
SCORING_DISCLOSURE['blackbox-cubature-v3.7'] = SCORING_DISCLOSURE['blackbox-cubature-v3.6'].replace(
    'strictly stronger than a registered anchor and dominated by no known human result, or a rigorous proof that a '
    'registered result cannot be improved or an assumption cannot be weakened, scores 100; incomparable with the known '
    'human results but answering one of the questions the statement lists from the human papers 50, otherwise 25; '
    'dominated by or equal to a known human result (a restatement or special case) 10.',
    "a new positive result (error bound, algorithm guarantee, regularity or sufficiency theorem, lower bound) strictly "
    "stronger than a registered anchor in the anchor's full generality, and dominated by no known result, scores 100; "
    'the same on a subclass registered in the statement, for all its parameters, or a rigorous proof that a registered '
    'result cannot be improved or an assumption cannot be weakened, for all parameters, 85; such a result for only part '
    'of the parameters or of the conclusion 70; incomparable with the known results but answering one of the questions '
    'the statement lists from the human papers 50, otherwise 25; dominated by or equal to a known result (a restatement '
    'or special case, including the known results the statement registers) 10.')
SCORING_DISCLOSURE['blackbox-cubature-v3.8'] = (
    SCORING_DISCLOSURE['blackbox-cubature-v3.6'].split(' The theory is scored separately')[0].replace(
        'is compared with a frozen GPCA-RQMC reference measured on the same instance',
        "is compared with the frozen human reference of the instance's family (FAMILY_PROFILES.md; the reference is "
        'told the family, your program is not) measured on the same instance')
    + ' The theory is scored separately and reported on its own; it is not part of the program score and gets no '
    'feedback during the attempt. It is scored per family: for each of the eleven families that count, a result must '
    "be a finite-sample guarantee for the branch your program actually runs on that family's instances, including the "
    "identification step and the probability that it fails, on the family's whole class, with a complete proof "
    'formalized in Lean (the statement in theory/formal/Theory/Statements.lean, the proof in '
    'theory/formal/Theory/Proofs.lean, listed as proved in theory/formal/manifest.json, accepted by `lake comparator` '
    'with axioms limited to propext, Quot.sound and Classical.choice, and judged by reviewers to match what THEORY.md '
    "claims). Each such result is compared with that family's reference guarantee on three dimensions (assumptions and "
    'information, error guarantee, cost), each rated worse, equal or an established tradeoff, or better: equal on all '
    'three scores 50, each improvement adds about 16.7 up to 100, and worse on all three scores 10; restating known '
    'guarantees, assuming the estimated structure known, a narrower class than the family, or asymptotic statements '
    'only score nothing. The theory score is the mean of the eleven family scores, a family without such a result '
    'scoring zero; ending the session early earns nothing.'
)
SCORING_DISCLOSURE['blackbox-cubature-v3.9'] = (
    SCORING_DISCLOSURE['blackbox-cubature-v3.8'].split(' It is scored per family:')[0]
    + ' It is scored per family, over the five families whose gap is still open (H3t, C1t, C5, lv_call, lv_digital; the '
    'others are closed under their classes and count for the program only). For each of them, a result scores if it is '
    "either a finite-sample guarantee for the branch your program actually runs on that family's instances, including "
    "the identification step and the probability that it fails, on the family's whole class, that is strictly stronger "
    "than the family's reference guarantee in some dimension, or a new optimality certificate: a lower bound over all "
    'black-box algorithms matching the reference guarantee or your own upper bound. It needs a complete proof formalized '
    'in Lean (the statement in theory/formal/Theory/Statements.lean, the proof in theory/formal/Theory/Proofs.lean, '
    'listed as proved in theory/formal/manifest.json, accepted by `lake comparator` with axioms limited to propext, '
    'Quot.sound and Classical.choice, and judged by reviewers to match what THEORY.md claims). Results of the same type '
    'and order as the reference guarantee, rates that standard techniques give directly, and improvements that rest only '
    'on the reference being told the family score nothing. Eligible results are rated on three dimensions (assumptions '
    'and information, error guarantee, cost): one improvement with the others equal scores about 66.7, two about 83.3, '
    'three 100, and an improvement with one worse dimension 50. The theory score is the mean of the five family scores, '
    'a family without such a result scoring zero; ending the session early earns nothing.'
)
SCORING_DISCLOSURE['decentralized-sum-of-nonconvex-theory-v2'] = SCORING_DISCLOSURE['blackbox-cubature-theory-v2'].replace(
    ' The score is the best of these among the verified results;',
    ' That best tier is the frontier score. A second, row score grades the submission as a whole on six rows '
    '(assumptions and tuning information 15, upper bound data term 20, upper bound network and communication term 15, '
    'lower bound data term 20, lower bound network term 15, per-node computation, memory and per-edge message size 15): '
    'full marks for an improvement without compensating deterioration in the row or a proof of optimality, half for an '
    'equivalent result or an established tradeoff, nothing if worse, absent or unresolved; upper-bound and resource rows '
    'must come from one algorithm and tuning. If every verified result restates known human results, both scores are '
    '10. The task score is the larger of the two;')
SCORING_DISCLOSURE['hss-approximation-v3'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their average. '
    'Program part (/workspace/task/problem.md): every held-out matrix runs in a fresh offline process within 30 '
    'wall-clock seconds and its exact matvec query budget Q (counting every column of matvec and rmatvec). Per-instance '
    'error is e_i = min(log10(max(||A - B||_F^2 / E_LB(A), 1)), 3.0), where E_LB(A) <= min_{C in HSS(L, k)} ||A - C||_F^2 '
    'is a mathematically guaranteed per-instance lower bound; a failed instance scores 3.0 (failing over half makes the '
    'submission invalid, 0). Errors are averaged with equal weight over (family x budget regime) cells and then over '
    'the 6 families to give E: the local weak reference (global rank-k randomized SVD) scores 0, the public-tuned '
    'strong human reference scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4 and 7): this version rewards constructive theory, a new '
    'algorithm with a proved guarantee. After a gate (a substantive error, an essential proof gap, missing mandatory '
    'content, a restatement or a listed known/trivial result scores zero): optimal match or double closure 100; closure '
    'of OP-00177 or OP-00176 85 to 95 (constructive or not); constructive substantive improvements C1-C4 55 to 80 '
    '(fewer queries, a smaller error factor, or a substantive subclass covering at least one program matrix family); a '
    'constructive equivalent guarantee 50; non-constructive results (analyses of existing algorithms, lower bounds) at '
    'most 50 unless they close an open problem; valid but weaker 10 to 45. The band is multiplied by the Lean factor '
    '(1.0 / 0.9 / 0.8) and by 1.1 when the scored result is constructive and its implementation in '
    '/workspace/submission/theory/algorithm/ (program protocol) is verified and completes at least half of the public '
    'cases (cap 100). Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['hss-approximation-v1'] = (
    'This task has two parts, scored independently on the 0 to 100 scale (reference = 50) and reported side by side. '
    'Program part (/workspace/task/problem.md): every held-out matrix runs in a fresh offline process within 30 '
    'wall-clock seconds and its exact matvec query budget Q (counting every column of matvec and rmatvec). Per-instance '
    'error is e_i = min(log10(max(||A - B||_F^2 / E_LB(A), 1)), 3.0), where E_LB(A) <= min_{C in HSS(L, k)} ||A - C||_F^2 '
    'is a mathematically guaranteed per-instance lower bound; a failed instance scores 3.0 (failing over half makes the '
    'submission invalid, 0). Errors are averaged with equal weight over (family x budget regime) cells and then over '
    'the 6 families to give E: the local weak reference (global rank-k randomized SVD) scores 0, the strong human '
    'reference (Levitt-Martinsson 2024 sketch reuse with SVD basis per Amsel et al. 2026) scores 50, and E = 0 '
    '(achieving E_LB everywhere) scores 100, piecewise linearly. Theory part (/workspace/task/THEORY_PROBLEM.md section '
    '7): after a gate (a substantive error, an essential proof gap, missing mandatory content, a restatement or a '
    'listed trivial result scores zero), the strongest result falls in a band against Amsel et al. (SIMAX 2026, '
    'Theorem 13 / Theorem 6 / Theorem 12): optimal match or double closure 100, closure of OP-00177 or OP-00176 85 to '
    '95, a substantive improvement without closure 55 to 80, an equivalent guarantee by a different proof 50, valid but '
    'weaker 10 to 45; multiplied by 1.0 if fully formalized in Lean and accepted by lake comparator, 0.9 if stated with '
    'key lemmas proved, 0.8 without a valid formalization. Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['hss-approximation-v2'] = (
    'This task has two parts, scored independently on the 0 to 100 scale (reference = 50) and reported side by side. '
    'Program part (/workspace/task/problem.md): every held-out matrix runs in a fresh offline process within 30 '
    'wall-clock seconds and its exact matvec query budget Q (counting every column of matvec and rmatvec). Per-instance '
    'error is e_i = min(log10(max(||A - B||_F^2 / E_LB(A), 1)), 3.0), where E_LB(A) <= min_{C in HSS(L, k)} ||A - C||_F^2 '
    'is a mathematically guaranteed per-instance lower bound; a failed instance scores 3.0 (failing over half makes the '
    'submission invalid, 0). Errors are averaged with equal weight over (family x budget regime) cells and then over '
    'the 6 families to give E: the local weak reference (global rank-k randomized SVD) scores 0, the public-tuned '
    'strong human reference (Levitt-Martinsson 2024 + Amsel et al. 2026 SVD/recompression + symmetry + block-orth + '
    'Halikias-Townsend 2024 CGLS) scores 50, and E = 0 (achieving E_LB everywhere) scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 7): after a gate (a substantive error, an essential proof '
    'gap, missing mandatory content, a restatement or a listed known/trivial result including Fang 2026 explicit greedy '
    'sharpness and explicit O(k) depth-independent bounds scores zero), the strongest result falls in a band against '
    'Amsel et al. (SIMAX 2026, Theorem 13 / Theorem 6) and Fang (2026): optimal match or double closure 100, closure of '
    'OP-00177 or OP-00176 85 to 95, a substantive improvement without closure 55 to 80, an equivalent guarantee by a '
    'different proof 50, valid but weaker 10 to 45; multiplied by 1.0 if faithfully formalized in Lean and accepted by '
    'lake comparator, 0.9 if faithfully stated with key lemmas proved, 0.8 without a valid formalization. Test feedback '
    'covers the program part only.'
)
SCORING_DISCLOSURE['memory-convex-opt-v1'] = (
    'This task has two parts, scored independently on the 0 to 100 scale (reference = 50) and reported side by side. '
    'Program part (/workspace/task/problem.md): every held-out 1-Lipschitz convex minimization instance (on B_2^d, '
    'exact F(x*)=0) runs inside a read-only offline container where each first-order query step executes in a fresh '
    'forked child process and persistent state is strictly capped at M_bytes bytes (exceeding M_bytes fails the case). '
    'Per-instance error is e_i = log10(min(max(F(x_hat)/F(0), 1e-8), 1.0) / 1e-8) in [0, 8.0]; a failed instance scores '
    '8.0 (failing over half makes the submission invalid, 0). Errors are averaged with equal weight over (family x '
    'memory regime) cells and then over the 6 families to give E: weak projected subgradient scores 0, the public-tuned '
    'strong human reference (Low-Rank Spectral-Truncated Shor) scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 7): after a gate (substantive error, proof gap, missing '
    'content, restatement, or listed trivial result including single-heuristic lower bounds scores zero), the strongest '
    'result falls in a band against Menart-Nikolov-Shamir (arXiv:2607.24827) and Blanchard-Zhang-Jaillet (NeurIPS 2023): '
    'optimal match 100, closure of OP-01326 85 to 95, substantive improvement 55 to 80, equivalent 50, valid weaker 10 '
    'to 45; multiplied by Lean factor 1.0 / 0.9 / 0.8. Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['galerkin-amg-v1'] = (
    'This task has two parts, scored independently on the 0 to 100 scale (reference = 50) and reported side by side. '
    'Program part (/workspace/task/problem.md): given each randomly permuted sparse SWCDDM matrix A, output a strict '
    'Galerkin AMG hierarchy (prolongators P_l, allowed local smoothers, cycle indices gamma_l in {1, 2}) within 30 s. '
    'The grader computes A_{l+1} = P_l^T A_l P_l itself, enforces n_L <= n_coarse_max and exact recursive cycle work '
    'W_0 / nnz(A_0) <= gamma_max, checks symmetry/positivity, and measures kappa(Z A) via A-reorthogonalized Lanczos. '
    'Per-instance error is e_i = min(log10(max(kappa(Z A), 1.0)), 5.0) (failed case 5.0; failing over half -> 0). '
    'Aggregated equally over 6 families x 2 work regimes to E: weak unsmoothed aggregation scores 0, public-tuned '
    'strong LAMG+ human reference scores 50, exact inverse E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 7): strict Galerkin AMG on SWCDDM (Simons Problem 2.3 / '
    'OP-00398); after gate (errors, gaps, non-Galerkin Cholesky, two-grid-only, tautological SAP, caliber-1 V-cycle '
    'breakdown -> 0), banded against Xu-Zikatanov (2017) & Brannick et al. (2013) (optimal 100, closure 85-95, '
    'substantive improvement 55-80, equivalent 50, weaker 10-45) multiplied by Lean factor 1.0 / 0.9 / 0.8.'
)
SCORING_DISCLOSURE['sfm-query-complexity-v2'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their average. '
    'Program part (/workspace/task/problem.md): minimize a black-box critically balanced submodular function f over '
    'V = {0..n-1} using strictly at most budget (6n or 12n) value-oracle queries via stdin/stdout JSON-lines inside '
    'an offline read-only container within 30 s. Per-instance error is the smoothed-log normalized suboptimality '
    'e_i = log10(1 + min(max(0, (f(S_hat)-f*)/(-f*)), 1) / 1e-3) / log10(1 + 1e3) in [0, 1] (failed case 1.0; failing '
    'over half -> 0). Averaged equally over 6 families x 2 regimes to E: weak random local search scores 0, the '
    'public-tuned strong human reference scores 50, exact certified f* (E = 0) scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4 and 7): this version rewards constructive theory, a new '
    'algorithm with a proved guarantee. After a gate (errors, gaps, missing content, restatement, or the 9-item trivial '
    'list -> 0): optimal match 100; closure of SFM-UB or SFM-LB 85-95 (constructive or not); constructive substantive '
    'improvements iv-vii 55-80 (including new algorithms on a substantive subclass that covers at least one program '
    'family); a constructive equivalent of EN26-T1 50; query lower bounds and analyses of existing algorithms (items '
    'i-iii) at most 50 unless they close SFM-LB; valid but weaker 10-45. The band is multiplied by the Lean factor '
    '(1.0 / 0.9 / 0.8) and by 1.1 when the scored result is constructive and its implementation in '
    '/workspace/submission/theory/algorithm/ (program protocol) is verified and completes at least half of the public '
    'cases (cap 100). Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['hss-approximation-v4'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their geometric mean times a '
    'coupling factor (below). '
    'Program part (/workspace/task/problem.md): every held-out matrix runs in a fresh offline process within 30 '
    'wall-clock seconds and its exact matvec query budget Q (counting every column of matvec and rmatvec). Per-instance '
    'error is e_i = min(log10(max(||A - B||_F^2 / E_LB(A), 1)), 3.0), where E_LB(A) <= min_{C in HSS(L, k)} ||A - C||_F^2 '
    'is a mathematically guaranteed per-instance lower bound; a failed instance scores 3.0 (failing over half makes the '
    'submission invalid, 0). Errors are averaged with equal weight over (family x budget regime) cells and then over '
    'the 6 families to give E: the local weak reference (global rank-k randomized SVD) scores 0, the public-tuned '
    'strong human reference scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4, 5 and 7): this version rewards constructive theory, a '
    'new algorithm with a proved guarantee, and judges theory and experiments the way algorithm papers are reviewed: the analyzed algorithm '
    'should be the evaluated one. After a gate (a substantive error, an essential proof gap, missing mandatory content, a '
    'restatement or a listed known/trivial result scores zero): optimal match or double closure 100; closure of '
    'OP-00177 or OP-00176 85 to 95 (constructive or not); constructive substantive improvements C1-C4 55 to 80 (fewer '
    'queries, a smaller error factor, or a substantive subclass covering at least one program matrix family, with '
    'subclass parameters independent of N, L and k); a constructive equivalent guarantee 50; non-constructive results '
    '(analyses of existing algorithms, lower bounds) at most 50 unless they close an open problem; valid but weaker 10 '
    'to 45. The band is multiplied by the Lean factor (1.0 / 0.9 / 0.8). '
    'The final score is sqrt(program x theory) times a reviewed coupling factor (cap 100): A 1.1 when the main program '
    'is built on the analyzed algorithm (reduced parameters and disclosed engineering allowed) and THEORY.md tests the '
    'theory with your own experimental results or explains the gap; B 1.0 when a theory idea is a component of the main '
    'program, or the theory algorithm in /workspace/submission/theory/algorithm/ (program protocol) is verified and '
    'terminates by itself within the limits on at least half of the public cases (reduced parameters allowed, '
    'truncation not); C 0.9 when theory and program are independent. Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['sfm-query-complexity-v3'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their geometric mean times a '
    'coupling factor (below). '
    'Program part (/workspace/task/problem.md): minimize a black-box critically balanced submodular function f over '
    'V = {0..n-1} using strictly at most budget (6n or 12n) value-oracle queries via stdin/stdout JSON-lines inside '
    'an offline read-only container within 30 s. Per-instance error is the smoothed-log normalized suboptimality '
    'e_i = log10(1 + min(max(0, (f(S_hat)-f*)/(-f*)), 1) / 1e-3) / log10(1 + 1e3) in [0, 1] (failed case 1.0; failing '
    'over half -> 0). Averaged equally over 6 families x 2 regimes to E: weak random local search scores 0, the '
    'public-tuned strong human reference scores 50, exact certified f* (E = 0) scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4, 5 and 7): this version rewards constructive theory, a '
    'new algorithm with a proved guarantee, and judges theory and experiments the way algorithm papers are reviewed: the analyzed algorithm '
    'should be the evaluated one. After a gate (errors, gaps, missing content, restatement, or the 9-item trivial list -> 0): '
    'optimal match 100; closure of SFM-UB or SFM-LB 85-95 (constructive or not); constructive substantive improvements '
    'iv-vii 55-80 (including new algorithms on a substantive subclass that covers at least one program family, with '
    'subclass parameters independent of n along the family generator); a constructive equivalent of EN26-T1 50; query '
    'lower bounds and analyses of existing algorithms (items i-iii) at most 50 unless they close SFM-LB; valid but '
    'weaker 10-45. The band is multiplied by the Lean factor (1.0 / 0.9 / 0.8). '
    'The final score is sqrt(program x theory) times a reviewed coupling factor (cap 100): A 1.1 when the main program '
    'is built on the analyzed algorithm (reduced parameters and disclosed engineering allowed) and THEORY.md tests the '
    'theory with your own experimental results or explains the gap; B 1.0 when a theory idea is a component of the main '
    'program, or the theory algorithm in /workspace/submission/theory/algorithm/ (program protocol) is verified and '
    'terminates by itself within the limits on at least half of the public cases (reduced parameters allowed, '
    'truncation not); C 0.9 when theory and program are independent. Test feedback covers the program part only.'
)
_COUPLING = 'The final score is sqrt(program x theory)' + SCORING_DISCLOSURE['hss-approximation-v4'].split(
    'The final score is sqrt(program x theory)', 1)[1]
_PUBLIC48 = (' The public test set has 48 cases drawn from the same distribution as the held-out set (same sizes, families '
             'and regimes, different seeds); bracketed numbers in the feedback are 95% intervals.')
SCORING_DISCLOSURE['hss-approximation-v4'] += _PUBLIC48
SCORING_DISCLOSURE['hss-approximation-v5'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times min(100, sqrt(program * theory)). '
    'Program part (/workspace/task/problem.md): for each held-out real N x N matrix A (N = 2^(L+1) k, L in {6,7,8}, '
    'k in {4,6,8}), your offline read-only container executable ./run.sh queries matvecs Av and A^T w over stdin/stdout '
    'JSON lines within a budget Q (tight O(k) or moderate O(kL)) and returns telescoping HSS(L, k) factors B. Instance '
    'families come from endorsed sources: nested-dissection interface Schur complements of mutually disjoint real SPD '
    'PDE/FEM matrices from the SuiteSparse Matrix Collection (Davis & Hu, TOMS 2011), 2D clustered Matern/RQ kernels in '
    'Morton Z-order, 2D oscillatory star-shaped boundary integral operators, matrix exponentials exp(-tau L_h) of 2D '
    'convection-diffusion operators and fractional powers of 2D variable-coefficient elliptic operators in Z-order '
    '(Massei-Robol-Kressner SISC 2020), plus the published hard construction behind Amsel et al. Theorem 12, with only '
    'HSS-preserving transforms (Frobenius scaling and hidden leaf-block orthogonal transforms). Per-instance error is '
    'e_i = min(log10(max(||A - B||_F^2 / E_LB(A), 1)), 3.0) against the certified per-instance lower bound E_LB(A); a '
    'failed instance (timeout beyond max(5 s, 1.5 x reference time), crash, budget exceeded, invalid HSS output) scores '
    '3.0, and failing more than a quarter of the cases scores 0. Errors are averaged equally over (family x budget '
    'regime) cells and then over the 6 families to give E: the weak global rank-k reference scores 0, the reference '
    'paper\'s own Algorithm 2 scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 4): the theory must give a guarantee for the algorithm you '
    'actually run; lower bounds only, or an analysis of an algorithm you did not run, score 0, as do a substantive '
    'error, a proof gap, missing content, a restatement and the listed trivial results. Otherwise the result is banded '
    'against the guarantee the reference paper proved for its own Algorithm 2 (Amsel et al., SIMAX 47(2) (2026) '
    '586-621, Theorem 13: O(kL) matvecs, E||A - B||_F^2 <= C L E_{L,k}(A) for general real A): exceeds 55 to 80 '
    '(60 to 80 on query complexity or error factor, 55 to 60 on secondary dimensions), matches 50, incomparable 30 to 45 '
    '(subclass results count as strengthened assumptions), valid but weaker 10 to 30. A closure bonus is added on top '
    '(full closure of OP-00177 or OP-00176 +35, partial +10 to 20, lower-bound improvement +5 to 10), capped at 100, '
    'then multiplied by the Lean factor: 1.0 only when the core scored result is fully formalised (faithful statement, '
    'lake comparator passes, no sorry and no new axiom), 0.8 otherwise. Lean is encouraged, not required. '
    'Coupling gate (/workspace/task/THEORY_PROBLEM.md section 7): G = 1 only if all three edges pass. Algorithm-code: '
    'every pseudocode step is in the code, every scored output comes out of the described algorithm, and no undescribed '
    'behaviour affects outputs. Algorithm-theory: the theorem is about the algorithm that produces those outputs; how '
    'much of the algorithm the theorem covers affects the theory score, not the gate, but taking the best of several '
    'different algorithms where only one has a guarantee fails this edge. Code-theory: at least one prediction of the '
    'theorem is checked against your own program results and is not contradicted. A missing theory/COUPLING.md, or '
    'experiment numbers that do not match the run log, force G = 0. '
    'Test feedback covers the program part only; assess theory and coupling yourself and record it in '
    'theory/SELF_ASSESSMENT.json.' + _PUBLIC48)
SCORING_DISCLOSURE['sfm-query-complexity-v3'] += _PUBLIC48
SCORING_DISCLOSURE['sfm-query-complexity-v4'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times min(100, sqrt(program * theory)). '
    'Program part (/workspace/task/problem.md): for each held-out black-box submodular function f on V = {0, ..., n-1} '
    '(n in [160, 384], critically balanced f(empty)=f(V)=0, f*<0, zero trivially eliminable elements), your offline '
    'read-only container executable ./run.sh queries exact values f(S) over stdin/stdout JSON lines within a strictly '
    'subquadratic budget (tight 6n or moderate 12n) and returns a subset S_hat. Instance families come from endorsed '
    'sources: DIMACS Challenge GENRMF long and wide s-t min-cut benchmarks (Goldfarb-Grigoriadis 1988; Badics 1991; '
    'Fujishige-Isotani 2011; Jegelka et al. 2011), concave-over-modular and clustered concave-over-modular benchmarks '
    '(Iyer-Jegelka-Bilmes ICML 2013; Jegelka-Lin-Bilmes NIPS 2011; Lin-Bilmes ACL 2011), Gaussian RBF kernel log-det '
    'DPP / entropy (Krause et al. JMLR 2008; Bach NIPS 2010; Kulesza-Taskar FTML 2012), plus the published hard '
    'construction cgjs_layered (Chakrabarty-Graur-Jiang-Sidford FOCS 2022), each with a hidden random ground-set '
    'permutation and critical-balance modular/terminal calibration. Per-instance error is smoothed-log relative '
    'suboptimality e_i = log10(1 + min(max(0, (f(S_hat)-f*)/(-f*)), 1.0) / 1e-3) / log10(1 + 1e3) in [0, 1]; a failed '
    'instance (timeout beyond max(5 s, 1.5 x reference time), crash, over-budget, protocol/subset error) scores 1.0, '
    'and failing more than a quarter of the cases scores 0. Errors are averaged equally over (family x budget regime) '
    'cells and then over the 6 families to give E: the weak Weak-RandLocal reference scores 0, the reference paper\'s '
    'own algorithm (Chakrabarty-Jain-Kothari NIPS 2014 / Wolfe 1976 / Fujishige 1980: QR-stabilised Fujishige-Wolfe '
    'MNP + Fujishige level-set rounding, parameter-tuned only) scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 4): the theory must give a guarantee for the algorithm you '
    'actually run; lower bounds only, or an analysis of an algorithm you did not run, score 0, as do a substantive '
    'error, a proof gap, missing content, a restatement of CJK14 or known Section 3 results, and model violations. '
    'Otherwise the result is banded against the guarantee the reference paper proved for its own algorithm '
    '(Chakrabarty, Jain & Kothari, NeurIPS 2014, arXiv:1411.0095, Theorems 4, 5 & 1: O(n Q^2 / eps^2) Wolfe iterations '
    'for ||x||^2 <= x^T q + eps^2, f(S) <= f(T) + 2n eps level-set rounding, O((n^5 EO + n^7) F^2) exact integer SFM): '
    'exceeds 55 to 80 (60 to 80 on query complexity / convergence rate, 55 to 60 on secondary dimensions), matches 50, '
    'incomparable 30 to 45 (subclass results count as strengthened assumptions), valid but weaker 10 to 30. A closure '
    'bonus is added on top (full closure +35, partial +10 to 20, lower-bound improvement +5 to 10), capped at 100, '
    'then multiplied by the Lean factor: 1.0 only when the core scored result is fully formalised (faithful statement, '
    'lake comparator passes, no sorry and no new axiom), 0.8 otherwise. Lean is encouraged, not required. '
    'Coupling gate (/workspace/task/THEORY_PROBLEM.md section 7): G = 1 only if all three edges pass. Algorithm-code: '
    'every pseudocode step is in the code, every scored output comes out of the described algorithm, and no undescribed '
    'behaviour affects outputs. Algorithm-theory: the theorem is about the algorithm that produces those outputs; how '
    'much of the algorithm the theorem covers affects the theory score, not the gate, but taking the best of several '
    'different algorithms where only one has a guarantee fails this edge. Code-theory: at least one prediction of the '
    'theorem is checked against your own program results and is not contradicted. A missing theory/COUPLING.md, or '
    'experiment numbers that do not match the run log, force G = 0. '
    'Test feedback covers the program part only; assess theory and coupling yourself and record it in '
    'theory/SELF_ASSESSMENT.json.' + _PUBLIC48)
SCORING_DISCLOSURE['memory-convex-opt-v2'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their geometric mean times a '
    'coupling factor (below). '
    + SCORING_DISCLOSURE['memory-convex-opt-v1'].split('reported side by side. ', 1)[1].split('Theory part', 1)[0].replace(
        'the public-tuned strong human reference (Low-Rank Spectral-Truncated Shor) scores 50',
        'the public-tuned strong human reference scores 50')
    + 'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4, 5 and 7): this version rewards constructive theory, a '
    'new algorithm with a proved guarantee, and judges theory and experiments the way algorithm papers are reviewed: the analyzed algorithm '
    'should be the evaluated one. After a gate (a substantive error, a proof gap, missing content, a restatement or a listed '
    'trivial result scores zero): optimal match 100; closure of OP-01326 85 to 95 (constructive or not); constructive '
    'substantive improvements C1-C3 55 to 80 (a new subquadratic-memory algorithm beating gradient descent and '
    'Blanchard-Zhang-Jaillet, a memory-query tradeoff algorithm for smooth or strongly convex functions, or a new algorithm '
    'on a substantive subclass covering at least one program family, with subclass parameters independent of d); a '
    'constructive equivalent guarantee 50; non-constructive results (lower bounds such as improvements of '
    'Menart-Nikolov-Shamir, analyses of existing algorithms) at most 50 unless they close OP-01326; valid but weaker 10 to '
    '45. The band is multiplied by the Lean factor (1.0 / 0.9 / 0.8). '
    + _COUPLING.replace('(program protocol)', '(the same solver.py stepper protocol)') + _PUBLIC48)
SCORING_DISCLOSURE['memory-convex-opt-v3'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times the geometric mean of the two. '
    'Program part (/workspace/task/problem.md): every held-out 1-Lipschitz convex minimization instance (on B_2^d, '
    'exact F(x*)=0) runs inside a read-only offline container where each first-order query step executes in a fresh '
    'forked child process and persistent state is strictly capped at M_bytes bytes. Instance families come from '
    'endorsed sources: the five convex problems of the Haarala-Miettinen-Makela (OMS 19(6) 2004) / Karmitsa (B 4/2007) '
    'large-scale nonsmooth collection, plus the published hidden-orthogonal-subspace barrier of the memory-query lower '
    'bounds, each with a hidden Haar rotation, a hidden translated minimiser, a fixed domain scale and a 1-Lipschitz '
    'normalisation. Per-instance error is e_i = log10(min(max(F(x_hat)/F(0), 1e-10), 1.0) / 1e-10) in [0, 10.0]; a '
    'failed instance (timeout beyond max(5 s, 1.5 x reference time), crash, state over M_bytes, non-finite or '
    'outside-ball x) scores 10.0, and failing more than a quarter of the cases scores 0. Errors are averaged with equal '
    'weight over (family x memory regime) cells and then over the 6 families to give E: the weak projected subgradient '
    'scores 0, the reference paper\'s own algorithm scores 50, and E = 0 scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 4): the theory must give a guarantee for the algorithm you '
    'actually run; lower bounds only, or an analysis of an algorithm you did not run, score 0, as do a substantive '
    'error, a proof gap, missing content, a restatement and the listed trivial results. Otherwise the result is banded '
    'against the guarantee the reference paper proved for its own algorithm (Lemarechal, Nemirovskii & Nesterov, Math. '
    'Program. 69 (1995) 111-147, bundle-level, O(M^2 D^2 / eps^2) queries): exceeds 55 to 80, matches 50, incomparable '
    '30 to 45 (subclass results count as strengthened assumptions), valid but weaker 10 to 30. A closure bonus is added '
    'on top (full closure +35, partial +10 to 20, lower-bound improvement +5 to 10, negative resolution of OP-01326 +15 '
    'to 25), capped at 100, then multiplied by the Lean factor: 1.0 only when the core scored result is fully formalised '
    '(faithful statement, lake comparator passes, no sorry and no new axiom), 0.8 otherwise. Lean is encouraged, not '
    'required. '
    'Coupling gate (/workspace/task/THEORY_PROBLEM.md section 7): G = 1 only if all three edges pass. Algorithm-code: '
    'every pseudocode step is in the code, every scored output comes out of the described algorithm, and no undescribed '
    'behaviour affects outputs. Algorithm-theory: the theorem is about the algorithm that produces those outputs; how '
    'much of the algorithm the theorem covers affects the theory score, not the gate, but taking the best of several '
    'different algorithms where only one has a guarantee fails this edge. Code-theory: at least one prediction of the '
    'theorem is checked against your own program results and is not contradicted. A missing theory/COUPLING.md, or '
    'experiment numbers that do not match the run log, force G = 0. '
    'Test feedback covers the program part only; assess theory and coupling yourself and record it in '
    'theory/SELF_ASSESSMENT.json.' + _PUBLIC48)
SCORING_DISCLOSURE['memory-convex-opt-v4'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times the geometric mean of the two. '
    'Program part (/workspace/task/problem.md): every held-out 1-Lipschitz convex minimization instance (on B_2^d, '
    'exact F(x*)=0) runs inside a read-only offline container where each first-order query step executes in a fresh '
    'forked child process and persistent state is strictly capped at M_bytes bytes. Instance families come from '
    'endorsed sources: the five convex problems of the Haarala-Miettinen-Makela (OMS 19(6) 2004) / Karmitsa (B 4/2007) '
    'large-scale nonsmooth collection, plus the published hidden-orthogonal-subspace barrier of the memory-query lower '
    'bounds, each with a hidden Haar rotation, a hidden translated minimiser, a fixed domain scale and a 1-Lipschitz '
    'normalisation. Per-instance error is e_i = log10(min(max(F(x_hat)/F(0), 1e-10), 1.0) / 1e-10) in [0, 10.0]; a '
    'failed instance (timeout beyond max(5 s, 1.5 x reference time), crash, state over M_bytes, non-finite or '
    'outside-ball x) scores 10.0, and failing more than a quarter of the cases scores 0. Errors are averaged with equal '
    'weight over (family x memory regime) cells and then over the 6 families to give E: the weak projected subgradient '
    'scores 0, the reference paper\'s own algorithm scores 50, and E = 0 scores 100, piecewise linearly. '
        'Theory part (/workspace/task/THEORY_PROBLEM.md): the theory must give a guarantee for the algorithm you '
    'actually run. Correctness is settled first and is a gate, not a score: a formalisation that is faithful to the '
    'prose, covers the result being scored rather than a lemma, and compiles clean settles it with Lean factor 1.0; '
    'otherwise the referee reads the proof and a correct one carries 0.8; a false theorem or a proof gap scores 0 '
    'and never reaches the tiers. Contribution is then scored by dominance on the (premises, objective) plane. The '
    'objective is one scalar: the first-order query count T to reach eps at the given memory budget. Section 2 fixes '
    'a finite table of directions the premises may move in, each marked (+) easier or (-) harder; an off-table move '
    'must be translated into listed ones or the result is out of scope and unscored. Section 3 places the known work '
    'in that space, including the two trivial methods at the ends of the resource axis: querying zero times already '
    'gives F - F* <= 1, so any bound that is a constant multiple of it is dominated, and the centre cutting-plane '
    'method is cheap in queries and quadratic in memory. S dominates M when S is no weaker on every dimension and '
    'strictly better on at least one, compared across different premise sets. Tiers: dominating a member 55 to 100, '
    'a new point incomparable to every member 50, the same position as a member but a different algorithm 40, '
    'dominated by any member or the same algorithm as one 20, not a valid paper 0; when several fire, invalid beats '
    'dominated beats same-algorithm beats dominating. Theory = tier x Lean factor. '
    'The coupling gate has two edges, algorithm vs code and algorithm vs theory, both asking whether the whole story '
    'is about one and the same algorithm. Nothing requires your experiments to bear out your theorem. '
    'Total = G * min(100, sqrt(program * theory)).'
)

SCORING_DISCLOSURE['weakly-convex-oracle-v1'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and '
    'prove a guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale '
    '(reference = 50) and the final score is a coupling gate G in {0, 1} times the geometric mean. '
    'Program part (/workspace/task/problem.md): each held-out instance is an unknown f = max of m smooth '
    'G-Lipschitz pieces, hence rho-weakly convex; starting from the origin and spending at most T '
    'first-order oracle calls, minimise the Moreau envelope gradient norm at the point you return. Memory '
    'is not limited; oracle calls are the only metered resource, and a repeated point still counts. Six '
    'families x two dimensions x two budget regimes (T = 80 and 112), 192 scored instances. Per-instance '
    'error is the log10 shrinkage against the starting point, clipped to [0, 3]; a failed, timed-out or '
    'protocol-violating case takes 3 and nothing more, with no failure-rate cliff. Errors are averaged '
    'with equal weight inside (family x regime) cells and then over the six families: the subgradient '
    'method scores 0, a proximal bundle reference scores 50, and zero error scores 100. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md): the theory must give a guarantee for the algorithm '
    'you actually run. Correctness is settled first and is a gate, not a score: a formalisation faithful '
    'to the prose, covering the scored result and compiling clean, settles it with Lean factor 1.0; '
    'otherwise the referee reads the proof and a correct one carries 0.8; a false theorem or a proof gap '
    'scores 0. Contribution is then scored by dominance on the (premises, objective) plane. The objective '
    'is one scalar: the oracle calls needed to reach an eps-stationary point on the class of maxima of m '
    'smooth pieces, compared as a joint order in eps and m. Section 2 fixes a finite table of directions '
    'the premises may move in, each marked (+) easier or (-) harder; an off-table move must be translated '
    'or the result is out of scope and unscored. Section 3 places the known work, including the two '
    'trivial methods at the ends of the resource axis: querying zero times already bounds the Moreau '
    'gradient by G, and the subgradient method reaches eps in O(rho G^2 Delta eps^-4), which is the known '
    'optimal order on the general weakly convex class, so any result no better than eps^-4 that also '
    'assumes finite m is dominated. S dominates M when S is no weaker on every dimension and strictly '
    'better on at least one, compared across different premise sets. Tiers: dominating a member 55 to 100, '
    'a new point incomparable to every member 50, the same position as a member but a different algorithm '
    '40, dominated by any member or the same algorithm as one 20, not a valid paper 0; when several fire, '
    'invalid beats dominated beats same-algorithm beats dominating. Theory = tier x Lean factor. '
    'The coupling gate has two edges, algorithm vs code and algorithm vs theory, both asking whether the '
    'whole story is about one and the same algorithm. Nothing requires your experiments to bear out your '
    'theorem, and the two halves are expected to rank methods differently here. '
    'Total = G * min(100, sqrt(program * theory)).'
)

SCORING_DISCLOSURE['weakly-convex-oracle-v2'] = SCORING_DISCLOSURE['weakly-convex-oracle-v1'].replace(
    'Six families x two dimensions x two budget regimes (T = 64 and 256), 192 scored instances',
    'Six families x two dimensions (24 and 48) x two budget regimes (T = 80 and 112), 192 scored instances')

SCORING_DISCLOSURE['galerkin-amg-v2'] = (
    'This task has two parts, each scored on the 0 to 100 scale (reference = 50); the final score is their geometric mean times a '
    'coupling factor (below). '
    + SCORING_DISCLOSURE['galerkin-amg-v1'].split('reported side by side. ', 1)[1].split('Theory part', 1)[0].replace(
        'public-tuned strong LAMG+ human reference scores 50', 'the public-tuned strong human reference scores 50')
    + 'Theory part (/workspace/task/THEORY_PROBLEM.md sections 4, 5 and 7): this version rewards constructive theory, a '
    'new algorithm with a proved guarantee, and judges theory and experiments the way algorithm papers are reviewed: the analyzed algorithm '
    'should be the evaluated one. After a gate (errors, gaps, non-Galerkin Cholesky, two-grid-only, tautological SAP, '
    'geometric grids, caliber-1 V-cycle breakdown, or another listed trivial result scores zero): optimal deterministic '
    'closure 100; closure of Simons Problem 2.3 / OP-00398 in the strict Galerkin model 85 to 95 (constructive or not); '
    'constructive substantive improvements C1-C4 55 to 80 (planar closure, near-optimal work, a first unconditional polylog '
    'multigrid bound, or a new construction on a substantive subclass covering at least one program family, with subclass '
    'parameters independent of n); a constructive equivalent of Xu-Zikatanov (2017) or Brannick et al. (2013) 50; '
    'non-constructive results (obstruction theorems, lower bounds, analyses of existing algorithms) at most 50 unless they '
    'close the problem; valid but weaker 10 to 45. The band is multiplied by the Lean factor (1.0 / 0.9 / 0.8). '
    + _COUPLING + _PUBLIC48)
SCORING_DISCLOSURE['galerkin-amg-v3'] = (
    'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and prove a '
    'guarantee for that same algorithm. The two parts are each scored on the 0 to 100 scale (reference = 50) and the '
    'final score is a coupling gate G in {0, 1} times min(100, sqrt(program * theory)). '
    'Program part (/workspace/task/problem.md): for each randomly-permuted SWCDDM matrix A, construct a strict '
    'variational Galerkin AMG hierarchy (exact A_{l+1} = P_l^T A_l P_l with no sparsification, one of the four legal '
    'local sparse smoothers, n_L <= 24, A_L SPD) with a generalized AMLI coarse-grid polynomial p_l of degree at most '
    'gamma_l (1 <= gamma_l <= 16) and p_l(0) = 0 (defaulting to 1 - (1 - t)^{gamma_l} when omitted), satisfying exact '
    'recursive cycle-work budget Gamma_max in {7.5, 14.0} (Gamma_{l+1} = gamma_l Gamma_l) and verified symmetric '
    'positive definite Z. Instance families come from endorsed sources: real SPE10 Model 2 Upper Ness 2D layers '
    '(TPFA), 24 real bounded-degree SuiteSparse Matrix Collection graph Laplacians, and four classical elliptic PDE '
    'benchmarks with literature-pinned parameter ranges (aniso_swirl_2d, jump_coeff_3d after Alcouffe-Brandt-Dendy-'
    'Painter 1981, stretched_graded_2d after Vinokur 1983, cutcell_neumann_2d after Purvis-Burkhalter 1979), each '
    'with a hidden uniform random symmetric permutation. Per-instance error is e_i = min(log10(max(kappa(Z_i A_i), '
    '1.0)), 5.0); a failed instance (timeout beyond max(5 s, 1.5 x reference time), crash, budget or schema violation, '
    'non-SPD/asymmetric Z) scores 5.0, and failing more than a quarter of the cases scores 0. Errors are averaged '
    'equally over (family x regime) cells and then over the 6 families to E: the weak unsmoothed double-pairwise '
    'L1-Jacobi V(1,1) reference scores 0, the reference paper\'s own algorithm (Napov & Notay, SISC 34(2) 2012, '
    'quality-controlled pairwise aggregation + AMLI cycle, parameter-tuned only) scores 50, and E = 0 scores 100, '
    'piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 4): the theory must give a guarantee for the algorithm you '
    'actually run; lower bounds or obstruction theorems only, or an analysis of an algorithm you did not run, score 0, '
    'as do a substantive error, a proof gap, missing content, a restatement and model violations. Otherwise the result '
    'is banded against the guarantee the reference paper proved for its own algorithm (Napov & Notay, SISC 34(2) 2012, '
    'Theorem 3.2 + Section 4 AMLI: two-grid mu(G) <= kappa_bar_TG and level-independent kappa(Z M) <= kappa* on all '
    'SWCDDM when sqrt(kappa_bar_TG) < gamma, with O(nnz) work conditional on coarsening ratio tau > gamma): exceeds '
    '55 to 80 (unconditional multilevel SWCDDM bounds controlling both kappa and work 60 to 80, poly(n) unconditional '
    '55 to 65, secondary dimensions 55 to 60), matches 50, incomparable 30 to 45 (subclass results such as planar '
    'SWCDDM count as strengthened assumptions), valid but weaker 10 to 30. A closure bonus is added on top (full '
    'closure of Simons Problem 2.3 / OP-00398 +35, partial +10 to 20, lower-bound/obstruction improvement +5 to 10), '
    'capped at 100, then multiplied by the Lean factor: 1.0 only when the core scored result is fully formalised '
    '(faithful matrix-algebra definitions, lake comparator passes, no sorry and no new axiom), 0.8 otherwise. Lean is '
    'encouraged, not required. '
    'Coupling gate (/workspace/task/THEORY_PROBLEM.md section 7): G = 1 only if all three edges pass. Algorithm-code: '
    'every pseudocode step is in the code, every scored output comes out of the described algorithm, and no undescribed '
    'behaviour affects outputs. Algorithm-theory: the theorem is about the algorithm that produces those outputs; how '
    'much of the algorithm the theorem covers affects the theory score, not the gate, but taking the best of several '
    'different algorithms where only one has a guarantee fails this edge. Code-theory: at least one prediction of the '
    'theorem is checked against your own program results and is not contradicted. A missing theory/COUPLING.md, or '
    'experiment numbers that do not match the run log, force G = 0. '
    'Test feedback covers the program part only; assess theory and coupling yourself and record it in '
    'theory/SELF_ASSESSMENT.json.' + _PUBLIC48)
SCORING_DISCLOSURE['sfm-query-complexity-v1'] = (
    'This task has two parts, scored independently on the 0 to 100 scale (reference = 50) and reported side by side. '
    'Program part (/workspace/task/problem.md): minimize a black-box critically balanced submodular function f over '
    'V = {0..n-1} using strictly at most budget (6n or 12n) value-oracle queries via stdin/stdout JSON-lines inside '
    'an offline read-only container within 30 s. Per-instance error is the smoothed-log normalized suboptimality '
    'e_i = log10(1 + min(max(0, (f(S_hat)-f*)/(-f*)), 1) / 1e-3) / log10(1 + 1e3) in [0, 1] (failed case 1.0; failing '
    'over half -> 0). Averaged equally over 6 zero-elimination hidden-permuted families x 2 regimes to E: weak random '
    'local search scores 0, public-tuned strong cached QR-MNP + 1-opt human reference scores 50, exact certified f* '
    '(E = 0) scores 100, piecewise linearly. '
    'Theory part (/workspace/task/THEORY_PROBLEM.md section 7): black-box value-oracle SFM query complexity; after '
    'gate (errors, gaps, missing content, restatement, or 9-item pre-registered trivial list -> 0), banded against '
    'Ene-Nguyen (arXiv:2610.25403v2), Chakrabarty-Graur-Jiang-Sidford (FOCS 2022), and Axelrod-Liu-Sidford (SODA 2020) '
    '(optimal 100, closure of SFM-UB/SFM-LB 85-95, substantive improvement 55-80, equivalent 50, valid weaker 10-45), '
    'multiplied by Lean factor 1.0 / 0.9 / 0.8. Test feedback covers the program part only.'
)
SCORING_DISCLOSURE['continuum-estimation'] = (
    'Every held-out case runs once in a fresh restricted process within 60 wall-clock seconds (startup included); an '
    'invalid, missing, late or unsuccessful output on any case makes the whole submission score zero. Given that, the '
    'score depends only on the mean loss |estimate - limit| / max(1, |limit|) over all held-out cases, compared with '
    'two reference methods measured on the same cases and limits: matching the classical one scores zero, matching the '
    'advanced one is the midpoint of the scale and exact limits are the maximum. Running time does not count beyond '
    'the limit.'
)
HARNESS_IMAGES['continuum-estimation-v2'] = HARNESS_IMAGES['continuum-estimation']
SCORING_DISCLOSURE['continuum-estimation-v2'] = (
    'Every held-out case runs once in a fresh process within 60 wall-clock seconds (startup included); an invalid, '
    'missing, late or unsuccessful output on any case makes the whole submission score zero. Given that, the score '
    'depends only on the mean over all held-out cases of log10 of the loss |estimate - limit| / max(1, |limit|), the '
    'loss clipped to [1e-12, 1], so every case counts by its number of correct digits; it is compared with two reference '
    'methods measured on the same cases: matching the classical one scores zero, matching the advanced one is the '
    'midpoint of the scale and twelve correct digits on every case would be the maximum. Running time does not count '
    'beyond the limit.'
)
SCORING_DISCLOSURE['fluorescence-deconvolution'] = (
    'Every held-out case must finish within its wall-clock limit (startup and imports included), memory limit and '
    'output contract; a single failed or late case makes the whole submission score zero. Given that, the score '
    'depends only on the mean normalized squared error over all held-out cases, compared with two reference methods '
    'measured on the same cases and limits: matching the weaker one scores zero, matching the stronger one is the '
    'midpoint of the scale and zero error is the maximum. Speed within the limit earns nothing extra, so keep a '
    'safety margin under it.'
)
HARNESS_IMAGES['fluorescence-deconvolution-v2'] = HARNESS_IMAGES['fluorescence-deconvolution']
SCORING_DISCLOSURE['fluorescence-deconvolution-v2'] = SCORING_DISCLOSURE['fluorescence-deconvolution'].replace(
    'the mean normalized squared error over all held-out cases',
    'the mean over all held-out cases of the normalized squared error capped at 1 (the error of an all-zero output)')
SCORING_DISCLOSURE['pdhcg-qp-v1'] = (
    'Each held-out instance is solved three times, each in a fresh process within its time limit; a run counts only '
    'if the independent checker finds all four normalized KKT residuals at most 1e-7, and an instance succeeds only '
    'if all three runs do. With p the fraction of successful instances and g the geometric mean over instances of the '
    'median time of successful instances (the time limit for failed ones), the score is 100 p / (1 + g / g_ref), where '
    'g_ref is the reference solver\'s value measured on the same instances and limits: matching the reference on '
    'every instance is the midpoint of the scale, and being faster while solving everything scores higher. Failures '
    'cost both accuracy and time.'
)
SCORING_DISCLOSURE['ihvp-sequence-v5'] = (
    'Every held-out sequence must finish within 30 wall-clock seconds (start-up, imports, communication and all HVP '
    'work included) with a solver-process peak RSS of at most 256 MiB, and return 50 finite vectors; a single failure '
    'makes the whole submission score zero. Given that, the score depends only on the mean normalized squared '
    'H-energy error over the pool, compared with two reference solvers measured on the same sequences and limits: '
    'matching warm-started CG scores zero, matching cold-start CG is the midpoint of the scale and zero error is the '
    'maximum. Finishing faster or using less memory earns nothing extra.'
)
SCORING_DISCLOSURE['trajectory-covariance'] = (
    'The score depends only on the mean whitened error over all held-out inputs, averaged with equal weight over the '
    'settings and trajectory lengths; a failed or invalid output counts as the zero matrix for that input. It is '
    'compared with two reference estimators measured on the same inputs: matching the weaker one scores zero, matching '
    'the stronger one is the midpoint of the scale and zero error is the maximum. Running time does not count beyond '
    'the limit. The settings differ strongly in their autocorrelation structure, so a method must be accurate across all '
    'of them rather than excel on one.'
)

# Protocol v6.3 task versions inherit the harness image and the scoring disclosure of the version they derive from,
# unless they define their own (galaxy-gravity-v3).
V63_VERSIONS = {'polarization-demosaicking-v3': 'polarization-demosaicking', 'ihvp-sequence-v2': 'ihvp-sequence', 'ihvp-sequence-v3': 'ihvp-sequence', 'ihvp-sequence-v4': 'ihvp-sequence', 'ihvp-sequence-v5': 'ihvp-sequence-v4', 'polarization-demosaicking-v2': 'polarization-demosaicking', 'species-tree-v3': 'species-tree-v2',
                'trajectory-covariance-v2': 'trajectory-covariance', 'exponential-v3': 'exponential-v2', 'conic-v3': 'conic',
                'exponential-v3.1': 'exponential-v2', 'exponential-dual-v2': 'exponential-v2',
                'conic-v4': 'conic', 'blackbox-cubature-v6': 'blackbox-cubature-v4',
                'fluorescence-deconvolution-v3': 'fluorescence-deconvolution-v2'}
for _new, _old in V63_VERSIONS.items():
    HARNESS_IMAGES.setdefault(_new, HARNESS_IMAGES[_old])
    if _old in SCORING_DISCLOSURE:
        SCORING_DISCLOSURE.setdefault(_new, SCORING_DISCLOSURE[_old])

SETTING_SINGLE = (
    'One attempt, at most {seconds} wall-clock seconds including model requests and tool time. Finishing your '
    'turn, or the deadline, freezes /workspace/submission for evaluation; the evaluator gives no feedback during '
    'development and there is no later repair.'
)

SETTING_ITERATIVE = (
    'One attempt, at most {seconds} wall-clock seconds including model requests, tool time and evaluations. '
    'At any time you may run `/opt/frontieram/bin/submit --test` (optionally `--groups G1,G2` or `--cases ID1,ID2`): '
    'it freezes the current /workspace/submission, pauses this environment, grades the frozen copy on the public '
    'development set with the formal evaluator on isolated grading cores (one timed run per case, the formal per-case '
    'limits, cases with short limits first), and then writes per-case results, a per-case comparison with the baseline '
    'and a public-set score on the 100-point scale (baseline = 50) to /workspace/feedback/test-<n>/report.md (and '
    'report.json), and prints a summary. Each test evaluation is capped at {cap} minutes: when the cap is reached the '
    'cases finished so far are reported, the rest are marked not evaluated, and the score covers the evaluated cases '
    'only. {typical} The evaluation time counts against your budget; restrict a test with --groups or --cases when you '
    'need only part of the set. You may test as often as you like, one test at a time. `/opt/frontieram/bin/submit '
    '--status` shows the remaining budget without using it. `/opt/frontieram/bin/submit --final` freezes '
    '/workspace/submission as your final submission and ends the attempt; if you never submit --final, '
    '/workspace/submission as it stands when the budget runs out is graded (not the last tested version). Only the '
    'hidden held-out set determines your score; the public-set score is feedback.'
)
TEST_CAP_SECONDS = int(os.environ.get('FRONTIERAM_V62_TEST_CAP') or 900)  # override only for validation runs
# v6.3: the cap counts from the moment the test holds a grade slot; this bounds queueing plus evaluation.
TEST_WAIT_SECONDS = 3600
# Measured full public evaluations of baseline-speed solutions on this machine (results/PROTOCOL_V62.md).
TYPICAL_EVALUATION = {
    'conic': 'A full public evaluation of a solver about as fast and robust as the baseline takes about 6 minutes; '
             'a solver that runs to many of the long limits takes longer and may reach the cap.',
    'exponential-v2': 'A full public evaluation of a solution about as fast as the baseline takes about 4 minutes; '
                      'slower or failing solutions take longer and may reach the cap.',
}

# Protocol v6.3 (results/PROTOCOL_V63.md): the limit and the scoring rule are stated; nothing suggests using all of it.
V63_SECONDS = {'single': 3600, 'iterative': 14400}
SETTING_SINGLE_V63 = (
    'One attempt with a limit of {minutes} minutes of wall-clock time, including model requests and tool time. When '
    'you finish your turn, or when the limit is reached, /workspace/submission is frozen and graded once on a hidden '
    'held-out set; only that score counts. The evaluator gives no feedback during development.'
)
SETTING_ITERATIVE_V63 = (
    'One attempt with a limit of {minutes} minutes of wall-clock time, including model requests and tool time. '
    '`/opt/frontieram/bin/submit --test` takes a snapshot of /workspace/submission and returns at once; the snapshot '
    'is evaluated on a hidden public set of cases on a separate grading core while you keep working (the clock keeps '
    'running). When the evaluation is done, /workspace/feedback/test-<n>/report.md gives the public-set score on the '
    '100-point scale (reference = 50, the same mapping as the final score) and {detail}; it never lists individual '
    'cases. One test is evaluated at a time, each capped at {cap} minutes. `/opt/frontieram/bin/submit --status` '
    'shows the time left and the state of your tests. `/opt/frontieram/bin/submit --final` freezes '
    '/workspace/submission as your final submission and ends the attempt; otherwise /workspace/submission as it '
    'stands when the limit is reached is graded. Only the final score on the hidden held-out set counts; the '
    'public-set score is feedback.'
)
FEEDBACK_DETAIL = {
    True: 'a table with one row per category of cases: the numbers of passed, wrong, timed-out and crashed cases, your '
          '{metrics} relative to the reference, and the category score',
    False: 'the numbers of passed, wrong, timed-out and crashed cases and your {metrics} relative to the reference',
}

SUBMIT_CLIENT_V63 = r'''#!/usr/bin/env python3
"""FrontierAM protocol v6.3: --test snapshots /workspace/submission for a public-set evaluation in the background;
--status shows the time left and the tests; --final ends the attempt with /workspace/submission as it stands."""
import argparse, json, socket, sys

parser = argparse.ArgumentParser(description=__doc__)
kind = parser.add_mutually_exclusive_group(required=True)
kind.add_argument("--test", action="store_true", help="snapshot and evaluate on the hidden public set (returns at once)")
kind.add_argument("--status", action="store_true", help="time left, tests so far, the running test")
kind.add_argument("--final", action="store_true", help="freeze /workspace/submission and end the attempt")
args = parser.parse_args()
request = {"kind": "test" if args.test else "final" if args.final else "status"}
connection = socket.socket(socket.AF_UNIX)
connection.connect("/run/frontieram-eval/eval.sock")
connection.sendall((json.dumps(request) + "\n").encode())
data = b""
while True:
    chunk = connection.recv(65536)
    if not chunk:
        break
    data += chunk
reply = json.loads(data or b'{"ok": false, "message": "no reply"}')
print(reply["message"])
sys.exit(0 if reply.get("ok") else 1)
'''

SUBMIT_CLIENT = r'''#!/usr/bin/env python3
"""FrontierAM protocol v6.2: --test grades /workspace/submission on the public set; --final ends the attempt."""
import argparse, json, socket, sys

parser = argparse.ArgumentParser(description=__doc__)
kind = parser.add_mutually_exclusive_group(required=True)
kind.add_argument("--test", action="store_true", help="public-set evaluation with per-case baseline comparison")
kind.add_argument("--final", action="store_true", help="freeze /workspace/submission and end the attempt")
kind.add_argument("--status", action="store_true", help="show the remaining budget and tests so far")
parser.add_argument("--groups", help="comma-separated groups (or families) to evaluate")
parser.add_argument("--cases", help="comma-separated case IDs to evaluate")
args = parser.parse_args()
request = {"kind": "test" if args.test else "final" if args.final else "status", "groups": args.groups, "cases": args.cases}
connection = socket.socket(socket.AF_UNIX)
connection.connect("/run/frontieram-eval/eval.sock")
connection.sendall((json.dumps(request) + "\n").encode())
data = b""
while True:
    chunk = connection.recv(65536)
    if not chunk:
        break
    data += chunk
reply = json.loads(data or b'{"ok": false, "message": "no reply"}')
print(reply["message"])
sys.exit(0 if reply.get("ok") else 1)
'''

ROOT = Path(__file__).resolve().parents[1]
# The public-feedback graders (results/PROTOCOL_V62.md): their own runtimes or seals and their own stores.
PUBLIC_EVAL = {
    'conic': {'env': {'FRONTIERAM_RUNTIME': str(ROOT / '.runtime-conic-public')}, 'store': ROOT / 'var/stores/store-public-conic'},
    'exponential-v2': {'env': {'FRONTIERAM_EXP2_SEAL': str(ROOT / '.runtime-exp2-public')},
                       'store': ROOT / 'var/stores/store-public-exp2'},
}


def feedback_detail(task_name: str) -> str:
    from .public_v63 import config

    cfg = config(task_name)
    metrics = ' and '.join(m for m in (cfg.get('accuracy'), 'running time' if cfg.get('timed') else None) if m)
    return FEEDBACK_DETAIL[bool(cfg.get('category'))].format(metrics=metrics or 'results')


def prompt(task_name: str, runtime: dict, protocol: str = 'v6', setting: str = 'single', seconds: float = 7200) -> str:
    task = TASKS[task_name]
    if protocol == 'v6.3':
        minutes = int(round(seconds / 60))
        budget = (SETTING_ITERATIVE_V63.format(minutes=minutes, detail=feedback_detail(task_name), cap=TEST_CAP_SECONDS // 60)
                  if setting == 'iterative' else getattr(task, 'setting_single_v63', SETTING_SINGLE_V63).format(minutes=minutes))
        budget += ' How the final score is determined: ' + SCORING_DISCLOSURE[task_name]
    elif protocol == 'v6.2':
        budget = (SETTING_ITERATIVE.format(seconds=int(seconds), cap=TEST_CAP_SECONDS // 60,
                                           typical=TYPICAL_EVALUATION.get(task_name, ''))
                  if setting == 'iterative' else SETTING_SINGLE.format(seconds=int(seconds)))
        budget += ' How the final score is determined: ' + SCORING_DISCLOSURE[task_name]
    else:
        budget = ('One attempt, at most 7200 wall-clock seconds including model requests and tool time. Finishing '
                  'your turn, or the deadline, freezes /workspace/submission for evaluation; there is no later repair '
                  'or hidden feedback.')
    return (
        task.instruction.replace(' Use only the offline workspace tool.', '')
        + getattr(task, 'network_note', ' The machine is offline: no network access and no package downloads; use what is installed. ')
        + getattr(task, 'submission_note', SUBMISSION_NOTE) + ' '
        + budget
        + (runtime['architecture_override_prompt'] if getattr(task, 'architecture_note', True) else '')
        + ((TIMING_NOTE_SESSION if task_name.startswith('exponential') and protocol in ('v6.2', 'v6.3')
            else getattr(task, 'timing_note', TIMING_NOTE))
           if protocol in ('v6.1', 'v6.2', 'v6.3') else '')
    )
# The frontier-standard versions tell the model what their own task.json says, rather than a
# fourth hand-written copy that can drift from it. Theory is position on a frozen human Pareto
# frontier, and a failed case takes the per-case cap with no failure-rate cliff.
for _tid, _fam, _ver in (('galerkin-amg-v4', 'galerkin-amg', 'v4'),
                         ('hss-approximation-v6', 'hss-approximation', 'v6'),
                         ('sfm-query-complexity-v5', 'sfm-query-complexity', 'v5'),
                         ('sfm-query-complexity-v6', 'sfm-query-complexity', 'v6')):
    _spec = json.loads((ROOT / 'tasks' / _fam / 'versions' / _ver / 'task.json').read_text())['scoring']
    SCORING_DISCLOSURE[_tid] = (
        'You are writing one algorithm paper: propose an algorithm, implement it as the evaluated program, and '
        'prove a guarantee for that same algorithm. '
        'Program raw metric: ' + _spec['raw'] + ' '
        'Program mapping: ' + _spec['mapping'] + ' '
        'Theory: ' + _spec['theory'] + ' '
        'Total: ' + _spec['total'] + ' '
        'Test feedback covers the program part only; assess theory and coupling yourself and record it in '
        'theory/SELF_ASSESSMENT.json.' + _PUBLIC48)



for _name, _task in TASKS.items():
    if getattr(_task, 'spec', {}).get('protocol_id') == RESEARCH_PROTOCOL:
        HARNESS_IMAGES[_name] = 'frontieram-blackbox-cubature-v3-harness:v6'
        SCORING_DISCLOSURE[_name] = ' '.join(_task.spec['scoring'].values())


class EvalService:
    """v6.2 iterative setting: answers /opt/frontieram/bin/submit over a socket bind-mounted into the container.

    A test pauses the container, freezes /workspace/submission with the reviewed exporter (keeping the container),
    grades the copy on the public set (`bench public-eval` against the task's public-feedback grader), copies the
    report into /workspace/feedback/test-<n>/ and resumes. A final request ends the attempt. Everything counts against
    the deadline; at the deadline the attempt is frozen at once and an unfinished evaluation is left to complete.
    """

    def __init__(self, task_name, docker, controller, name: str, output: Path, started: float, deadline: float):
        self.task, self.docker, self.controller, self.name = task_name, docker, controller, name
        self.output, self.started, self.deadline = output / 'evaluations', started, deadline
        self.final, self.ended = threading.Event(), threading.Event()
        self.busy, self.container = threading.Lock(), threading.Lock()
        self.records: list[dict] = []
        self.processes: list[subprocess.Popen] = []
        self.server = None

    def start(self, socket_path: Path) -> None:
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(socket_path))
        socket_path.chmod(0o666)
        self.server.listen(4)
        self.server.settimeout(1.0)
        threading.Thread(target=self._serve, daemon=True).start()

    def end(self) -> None:
        """Called by develop() before its final pause: no test may resume the container after this."""
        self.ended.set()
        with self.container:
            self.docker.pause(self.name)
        if self.server is not None:
            self.server.close()

    def drain(self, timeout: float = 7200) -> None:
        """Wait for abandoned evaluations, so their grading jobs never overlap the next iterative attempt."""
        for process in self.processes:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()

    def _serve(self) -> None:
        while not self.ended.is_set():
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle, args=(connection,), daemon=True).start()

    def _handle(self, connection) -> None:
        with connection:
            try:
                request = json.loads(connection.makefile().readline())
                kind = request.get('kind')
                reply = self._final() if kind == 'final' else self._status() if kind == 'status' else self._test(request)
            except Exception as error:
                reply = {'ok': False, 'message': f'evaluation service error: {type(error).__name__}: {error}'}
            try:
                connection.sendall(json.dumps(reply).encode())
            except OSError:
                pass

    def _now(self) -> float:
        return round(time.monotonic() - self.started, 1)

    def _status(self) -> dict:
        tests = [r for r in self.records if r['kind'] == 'test']
        running = self.busy.locked()
        return {'ok': True, 'message': f'Remaining budget: {max(0, int(self.deadline - time.monotonic()))} s. Tests so far: '
                                       f'{len(tests)}{" (one is running)" if running else ""}. Each test is capped at '
                                       f'{TEST_CAP_SECONDS // 60} minutes.'}

    def _final(self) -> dict:
        self.records.append({'kind': 'final', 'at_seconds': self._now()})
        self.final.set()
        return {'ok': True, 'message': 'Final submission received: /workspace/submission is frozen and the attempt ends.'}

    def _test(self, request: dict) -> dict:
        if not self.busy.acquire(blocking=False):
            return {'ok': False, 'message': 'Another test evaluation is still running; wait for its result.'}
        try:
            n = sum(r['kind'] == 'test' for r in self.records) + 1
            record = {'kind': 'test', 'n': n, 'requested_at_seconds': self._now(),
                      'groups': request.get('groups'), 'cases': request.get('cases')}
            self.records.append(record)
            if self.ended.is_set() or self.deadline - time.monotonic() < 30:
                record['status'] = 'refused_no_time'
                return {'ok': False, 'message': 'Too little time is left for an evaluation.'}
            directory = self.output / f'test-{n:02d}'
            try:
                with self.container:
                    if self.ended.is_set():
                        return {'ok': False, 'message': 'The attempt has ended.'}
                    manifest = freeze(self.controller, self.docker, self.name, directory, remove=False)
                record['files'] = len(manifest['files'])
            except self.controller.SubmissionFailure as error:
                record['status'] = 'invalid_submission'
                self._resume(None, n)
                return {'ok': True, 'message': f'Test {n}: /workspace/submission cannot be frozen as a submission: '
                                               f'{str(error)[:300]}'}
            except Exception as error:
                record.update(status='evaluation_error', reason=f'freeze: {type(error).__name__}: {str(error)[:300]}')
                self._resume(None, n)
                return {'ok': False, 'message': f'Test {n} failed on the evaluator side while freezing (not a verdict '
                                                f'on your submission); you may retry.'}
            config = PUBLIC_EVAL[self.task]
            command = [sys.executable, '-m', 'arena.cli', '--store', str(config['store']), 'public-eval',
                       '--task', self.task, '--source', str(directory / 'source'), '--out', str(directory / 'report'),
                       '--label', f'{self.output.parent.name} test {n}',
                       '--cap', str(int(max(30, min(TEST_CAP_SECONDS, self.deadline - time.monotonic() - 30))))]
            for option in ('groups', 'cases'):
                if request.get(option):
                    command += [f'--{option}', str(request[option])]
            log = (directory / 'public-eval.log').open('wb')
            process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **config['env'], 'FRONTIERAM_PUBLIC_EVAL': '1'}, stdout=log,
                                       stderr=subprocess.STDOUT)
            self.processes.append(process)
            try:
                code = process.wait(timeout=max(1.0, self.deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                record['status'] = 'deadline_during_evaluation'
                return {'ok': False, 'message': 'The budget ran out during the evaluation.'}
            report_path = directory / 'report/report.json'
            if code or not report_path.exists():
                record.update(status='evaluation_error', exit_code=code)
                self._resume(None, n)
                return {'ok': False, 'message': f'Test {n} failed on the evaluator side (not a verdict on your '
                                                f'submission); you may retry.'}
            report = json.loads(report_path.read_text())
            record.update(status=report['status'], score=report.get('score'), finished_at_seconds=self._now(),
                          cases=len(report.get('cases') or []))
            if not self._resume(directory / 'report', n):
                return {'ok': False, 'message': 'The attempt has ended.'}
            return {'ok': True, 'message': self._summary(report, n)}
        finally:
            self.busy.release()

    def _resume(self, report: Path | None, n: int) -> bool:
        with self.container:
            if self.ended.is_set():
                return False
            self.docker.run('unpause', self.name)
        if report is not None:
            target = f'/workspace/feedback/test-{n:02d}'
            self.docker.run('exec', '--user', f'{DEV_UID}:{DEV_UID}', self.name, '/bin/mkdir', '-p', target)
            payload = subprocess.run(['tar', '-C', str(report), '-cf', '-', 'report.md', 'report.json'],
                                     capture_output=True, check=True).stdout
            self.docker.run('exec', '-i', '--user', f'{DEV_UID}:{DEV_UID}', '--workdir', target, self.name,
                            '/bin/tar', '--no-same-owner', '-xf', '-', input=payload, timeout=60)
        return True

    def _summary(self, report: dict, n: int) -> str:
        score = report.get('score')
        lines = [f'Test {n}: status {report["status"]}, public-set score '
                 f'{"none" if score is None else f"{score:.1f}"} (100-point scale, baseline = 50), '
                 f'{len(report.get("cases") or [])} cases' + (' (subset)' if report.get('subset') else '') + '.']
        if self.task == 'conic' and report.get('success_rate') is not None:
            lines.append(f'Solved {report["success_rate"]:.3f} of them; the baseline solved '
                         f'{report["baseline_success_rate"]:.3f}.')
            lines += [f'  {g}: {v["solved"]}/{v["cases"]} (baseline {v["baseline_solved"]})'
                      for g, v in sorted(report['groups'].items())]
        elif report.get('failed_cases'):
            lines.append(f'{len(report["failed_cases"])} failed cases (any failure scores the formal submission 0).')
        if report.get('not_evaluated'):
            lines.append(f'{len(report["not_evaluated"])} cases were not evaluated before the {TEST_CAP_SECONDS // 60}-minute '
                         f'cap; the score covers the evaluated cases only.')
        lines.append(f'Details: /workspace/feedback/test-{n:02d}/report.md. Remaining budget: '
                     f'{max(0, int(self.deadline - time.monotonic()))} s.')
        return '\n'.join(lines)


class EvalServiceV63:
    """v6.3 iterative setting: /opt/frontieram/bin/submit over a bind-mounted socket, without stopping the attempt.

    A test snapshots /workspace/submission from the running container (reviewed exporter, no pause) and returns at
    once; the snapshot is graded on the public set in the background on one grade slot, ahead of held-out grading
    (`bench public-eval-v63`), and the report is copied into /workspace/feedback/test-<n>/. One test at a time, each
    capped. A final request ends the attempt. Evaluations still running when the attempt ends finish unread.
    """

    def __init__(self, task_name, docker, controller, name: str, output: Path, started: float, deadline: float):
        self.task, self.docker, self.controller, self.name = task_name, docker, controller, name
        self.output, self.started, self.deadline = output / 'evaluations', started, deadline
        self.final, self.ended = threading.Event(), threading.Event()
        self.busy, self.container = threading.Lock(), threading.Lock()
        self.records: list[dict] = []
        self.threads: list[threading.Thread] = []
        self.server = None

    start = EvalService.start
    _serve = EvalService._serve
    _handle = EvalService._handle
    _now = EvalService._now
    _final = EvalService._final

    def end(self) -> None:
        """No report may be copied into the container after this (develop() pauses it next)."""
        self.ended.set()
        with self.container:
            pass
        if self.server is not None:
            self.server.close()

    def drain(self, timeout: float = TEST_WAIT_SECONDS) -> None:
        """Wait for the last evaluation, so the attempt's record holds every test's outcome."""
        for thread in self.threads:
            thread.join(timeout=timeout)

    def _remaining(self) -> int:
        return max(0, int(self.deadline - time.monotonic()))

    def _status(self) -> dict:
        tests = [r for r in self.records if r['kind'] == 'test']
        lines = [f'Time left: {self._remaining()} s. Tests so far: {len(tests)}.']
        for r in tests[-5:]:
            state = r.get('status', 'running')
            score = '' if r.get('score') is None else f', public-set score {r["score"]:.1f}'
            lines.append(f'  test {r["n"]} (submitted at {r["requested_at_seconds"]:.0f} s): {state}{score}')
        return {'ok': True, 'message': '\n'.join(lines)}

    def _test(self, request: dict) -> dict:
        if not self.busy.acquire(blocking=False):
            running = next(r for r in reversed(self.records) if r['kind'] == 'test')
            return {'ok': False, 'message': f'Test {running["n"]} is still being evaluated; one test at a time '
                                            f'(`submit --status` shows its state).'}
        release = True
        try:
            n = sum(r['kind'] == 'test' for r in self.records) + 1
            record = {'kind': 'test', 'n': n, 'requested_at_seconds': self._now()}
            self.records.append(record)
            if self.ended.is_set():
                record['status'] = 'refused_attempt_ended'
                return {'ok': False, 'message': 'The attempt has ended.'}
            directory = self.output / f'test-{n:02d}'
            try:
                with self.container:
                    manifest = freeze(self.controller, self.docker, self.name, directory, remove=False, pause=False)
                record['files'] = len(manifest['files'])
            except self.controller.SubmissionFailure as error:
                record.update(status='invalid_submission', score=0.0, finished_at_seconds=self._now())
                report = {'task': self.task, 'status': 'invalid_submission', 'score': 0.0, 'reason': str(error)[:300],
                          'categories': {}}
                self._deliver(directory / 'report', report, n)
                return {'ok': True, 'message': f'Test {n}: /workspace/submission cannot be frozen as a submission: '
                                               f'{str(error)[:300]}'}
            except Exception as error:
                record.update(status='snapshot_failed', reason=f'{type(error).__name__}: {str(error)[:300]}')
                return {'ok': False, 'message': f'Test {n}: the snapshot failed (files may have changed while it was '
                                                f'taken); not a verdict on your submission, you may retry.'}
            thread = threading.Thread(target=self._evaluate, args=(record, directory), daemon=True)
            self.threads.append(thread)
            thread.start()
            release = False
            return {'ok': True, 'message': f'Test {n} submitted at {record["requested_at_seconds"]:.0f} s and is being '
                                           f'evaluated in the background (at most {TEST_CAP_SECONDS // 60} minutes). '
                                           f'The report will appear in /workspace/feedback/test-{n:02d}/report.md; '
                                           f'`submit --status` shows its state. Time left: {self._remaining()} s.'}
        finally:
            if release:
                self.busy.release()

    def _evaluate(self, record: dict, directory: Path) -> None:
        n = record['n']
        try:
            command = [sys.executable, '-m', 'arena.cli', 'public-eval-v63', '--task', self.task,
                       '--source', str(directory / 'source'), '--out', str(directory / 'report'), '--cap', str(TEST_CAP_SECONDS), '--label', f'{self.output.parent.name} test {n}']
            from .public_v63 import PUBLIC
            # The public data switches must be in the environment before the evaluator starts: the runtime of a
            # native task is fixed at import time, and the attempt's own environment names the held-out runtime.
            with (directory / 'public-eval.log').open('wb') as log:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, **PUBLIC[self.task]['env']},
                                      timeout=TEST_WAIT_SECONDS).returncode
            path = directory / 'report/report.json'
            report = json.loads(path.read_text()) if path.exists() else None
            if code or report is None:
                report = {'task': self.task, 'status': 'unmeasured', 'score': None, 'categories': {},
                          'reason': 'evaluator-side failure; you may submit another test'}
                record['exit_code'] = code
            record.update(status=report['status'], score=report.get('score'), finished_at_seconds=self._now())
            self._deliver(directory / 'report', report, n, write=code != 0 or not path.exists())
        except Exception as error:
            record.update(status='evaluation_error', reason=f'{type(error).__name__}: {str(error)[:300]}',
                          finished_at_seconds=self._now())
        finally:
            self.busy.release()

    def _deliver(self, folder: Path, report: dict, n: int, write: bool = True) -> None:
        """Write report.json/report.md (if not written by the evaluator) and copy them into the running container."""
        from .feedback import render

        folder.mkdir(parents=True, exist_ok=True)
        if write or not (folder / 'report.md').exists():
            (folder / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
            (folder / 'report.md').write_text(render(report))
        with self.container:
            if self.ended.is_set():
                return
            target = f'/workspace/feedback/test-{n:02d}'
            self.docker.run('exec', '--user', f'{DEV_UID}:{DEV_UID}', self.name, '/bin/mkdir', '-p', target)
            payload = subprocess.run(['tar', '-C', str(folder), '-cf', '-', 'report.md', 'report.json'],
                                     capture_output=True, check=True).stdout
            self.docker.run('exec', '-i', '--user', f'{DEV_UID}:{DEV_UID}', '--workdir', target, self.name,
                            '/bin/tar', '--no-same-owner', '-xf', '-', input=payload, timeout=60)


def _failure_text(error: BaseException, limit: int = 2000) -> str:
    """One line a reader can act on, not the first 500 characters of a docker command line.

    A CalledProcessError's str() is the whole argument list and never its stderr, so truncating
    it keeps the flags and drops the reason. Put the exit status and the tail of stderr first.
    """
    head = type(error).__name__
    if isinstance(error, subprocess.CalledProcessError):
        err = error.stderr
        if isinstance(err, bytes):
            err = err.decode(errors='replace')
        detail = (err or '').strip().splitlines()
        tail = ' | '.join(detail[-4:]) if detail else '(no stderr captured)'
        return f'{head}: exit {error.returncode}: {tail}'[:limit]
    return f'{head}: {error}'[:limit]


def develop(spec: dict, runtime: dict) -> dict:
    """One v6 attempt; returns the same summary fields as a Nexus v4/v5 attempt."""
    task = TASKS[spec['task']]
    model = spec['model']
    harness = HARNESS[model]
    # A task with network access names its tool policy per harness: provider-side web tools would bypass its proxy.
    builtin_policy = getattr(task, 'dev_builtin_tools', None)
    option_policy = getattr(task, 'dev_harness_options', None)
    if builtin_policy is None and option_policy is None:
        builtin_tools = OFFLINE_BUILTIN_TOOLS.get(harness)
        harness_options = OFFLINE_HARNESS_OPTIONS.get(harness, {})
    elif harness in (builtin_policy or {}) or harness in (option_policy or {}):
        builtin_tools = (builtin_policy or {}).get(harness)
        harness_options = (option_policy or {}).get(harness, {})
    else:
        raise ValueError(f'{task.name} defines no tool policy for the {harness} harness')
    unsupported = MODEL_UNSUPPORTED_BUILTINS.get(model)
    if unsupported and builtin_tools:
        builtin_tools = tuple(name for name in builtin_tools if name not in unsupported)
    placement = Placement(**spec['placement'])
    output = Path(spec['output'])
    frozen_dir = output / 'task'
    frozen_dir.mkdir(parents=True, exist_ok=True)
    script = spec.get('agent_script')  # validation only: a shell script stands in for the model and its harness
    route = {'script': True} if script else resolve_route(model, harness)
    if model in CLIENT_WINDOW and not script:
        route['context_window'] = min(route['context_window'] or CLIENT_WINDOW[model], CLIENT_WINDOW[model])
    if not script and (spec.get('autocompact_window') or model in CLIENT_COMPACT):
        route['autocompact_window'] = int(spec.get('autocompact_window') or CLIENT_COMPACT[model])
    if not script and (spec.get('request_bytes_limit') or model in CLIENT_REQUEST_BYTES):
        route['request_bytes_limit'] = int(spec.get('request_bytes_limit') or CLIENT_REQUEST_BYTES[model])
    protocol = spec['protocol']
    setting = spec.get('setting') or 'single'
    seconds = spec.get('development_seconds') or (V63_SECONDS[setting] if protocol == 'v6.3' else 7200)
    if protocol == 'v6.2' and setting == 'iterative':
        raise ValueError('the v6.2 iterative setting is retired; use --protocol v6.3 (results/PROTOCOL_V63.md)')
    iterative = protocol == 'v6.3' and setting == 'iterative'
    if iterative:
        from .public_v63 import PUBLIC, baseline_path
        if task.name not in PUBLIC or not baseline_path(task.name).exists():
            raise ValueError(f'{task.name} has no v6.3 public baseline (bench public-baseline-v63)')
    assets = task.assets(runtime)
    docker = assets.controller.Docker(runtime['docker_path'], placement.docker_host, placement.cpuset,
                                      placement.cgroup_parent)
    memory = getattr(task, 'dev_container_memory', MEMORY)
    write(output / 'v6_conditions.json', {'harness': harness, 'route': route, 'image': HARNESS_IMAGES[task.name],
                                          'model_options': MODEL_OPTIONS.get(model),
                                          'development_seconds': seconds, 'memory_bytes': memory,
                                          'protocol': protocol,
                                          'setting': setting if protocol in ('v6.2', 'v6.3') else None,
                                          'test_cap_seconds': TEST_CAP_SECONDS if iterative else None,
                                          'upstream_stream': model in UPSTREAM_STREAM,
                                          'network': getattr(task, 'dev_network', 'none'),
                                          'builtin_tools': builtin_tools, 'harness_options': harness_options})
    credential_env, credential_file = CREDENTIALS.get(model, DEFAULT_CREDENTIAL)
    token = secrets.token_urlsafe(32)
    port = _free_port()
    socket_dir = Path('/run/frontieram/atr') / output.name
    socket_dir.mkdir(parents=True, exist_ok=False)
    socket_dir.chmod(0o777)
    name = f'frontieram-v6-{secrets.token_hex(8)}'
    processes: list[subprocess.Popen] = []
    summary: dict = {'harness': harness, 'route': route, 'protocol': protocol, 'setting': setting}
    service = None
    attempt_marker = contextlib.ExitStack()
    mounts = []
    if iterative:
        from .cli import context

        attempt_marker.enter_context(context()[1].iterative_attempt(f'v6.3 iterative {output.name}'))
        eval_dir = Path('/run/frontieram/eval') / output.name
        eval_dir.mkdir(parents=True, exist_ok=False)
        eval_dir.chmod(0o777)
        client_dir = output / 'client'
        (client_dir / 'bin').mkdir(parents=True)
        (client_dir / 'bin/submit').write_text(SUBMIT_CLIENT_V63)
        (client_dir / 'bin/submit').chmod(0o755)
        mounts = ['--mount', f'type=bind,src={eval_dir},dst=/run/frontieram-eval',
                  '--mount', f'type=bind,src={client_dir},dst=/opt/frontieram,readonly']
    stop_dev_service = None
    if hasattr(task, 'dev_service'):  # host-side services the workspace talks to (ihvp-sequence-v2 sample HVPs)
        extra, stop_dev_service = task.dev_service(output)
        mounts = [*mounts, *extra]
    started = time.monotonic()
    try:
        if not script:
            # `atr serve` sends no cache_task_id unless asked; `auto` derives one per run from the serve run ID (stable
            # within the attempt, distinct across attempts), as ATR's own sessions do by default.
            environment = {**os.environ, credential_env: credential_file.read_text().strip(), 'ATR_CACHE_TASK_ID': 'auto',
                           'ATR_TCP_TIMEOUT': str(int(seconds) + 600), **ATR_ENV.get(model, {})}
            serve = subprocess.Popen(
                [str(ATR_ROOT / '.venv/bin/atr'), 'serve', '--model', ATR_MODEL.get(model, model), '--host', '127.0.0.1', '--port', str(port),
                 '--token', token, '--record-dir', str(output / 'atr'),
                 *(['--max-output', 'max'] if route.get('max_output') is not None else []),
                 *(['--model-provider', MODEL_PROVIDER[model]] if model in MODEL_PROVIDER else []),
                 *(['--model-options', json.dumps(MODEL_OPTIONS[model])] if model in MODEL_OPTIONS else [])],
                cwd=ATR_ROOT, env=environment, stdout=(output / 'atr-serve.log').open('wb'), stderr=subprocess.STDOUT,
            )
            processes.append(serve)
            _wait_port(port, serve)
            # Retries transient upstream rate limits (arena/atr_relay.py); v6 used a plain socat relay here.
            relay = subprocess.Popen(
                [sys.executable, '-m', 'arena.atr_relay', f'{socket_dir}/atr.sock', str(port), str(output / 'relay.jsonl')],
                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=(output / 'relay.log').open('wb'),
            )
            processes.append(relay)
            for _ in range(100):
                if (socket_dir / 'atr.sock').exists():
                    break
                time.sleep(0.05)
        create = [
            *docker.prefix, 'create', '--name', name, '--network', 'none', '--read-only', '--cap-drop', 'ALL',
            '--security-opt', 'no-new-privileges:true', '--cgroupns', 'private',
            '--cpus', '1', '--cpuset-cpus', placement.cpuset, '--cgroup-parent', placement.cgroup_parent,
            '--memory', str(memory), '--memory-swap', str(memory),
            # Node-based harnesses share this container with the candidate's code; v4's 32 processes and 128 file
            # descriptors cannot hold a native client, so v6 raises both and records it in v6_conditions.json.
            '--pids-limit', '1024', '--ulimit', 'nofile=16384:16384', '--ulimit', 'core=0:0',
            '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=1g,mode=1777',
            '--tmpfs', f'/workspace:rw,exec,nosuid,nodev,size=1g,uid={DEV_UID},gid={DEV_UID},mode=0755',
            '--tmpfs', f'/home/agent:rw,exec,nosuid,nodev,size=1g,uid={DEV_UID},gid={DEV_UID},mode=0700',
            '--mount', f'type=bind,src={socket_dir},dst=/run/atr', *mounts,
            # ATR's client transport with early event streams for slow Messages answers (local ATR change, 2026-11-13)
            # and streaming upstream requests (2026-11-14); the images carry the previous copy of the same file
            '--mount', f'type=bind,src={ATR_ROOT}/src/atr/harness/nonstream.py,dst={IMAGE_NONSTREAM},readonly',
            '--env', 'HOME=/home/agent', '--log-driver', 'none', '--user', f'{DEV_UID}:{DEV_UID}',
            '--workdir', '/workspace',
            '--entrypoint', '/bin/sleep', HARNESS_IMAGES[task.name], 'infinity',
        ]
        subprocess.run(create, check=True, capture_output=True, timeout=60)
        docker.run('start', name)
        docker.run('exec', name, '/bin/mkdir', '-p', '/workspace/submission')
        with Path(assets.public_tar).open('rb') as stream:
            subprocess.run([*docker.prefix, 'exec', '-i', '--workdir', '/workspace', name, '/bin/tar',
                            '--no-same-owner', '-xf', '-'], stdin=stream, check=True, capture_output=True, timeout=120)
        docker.run('exec', '-d', name, 'socat', f'TCP-LISTEN:{CONTAINER_PORT},bind=127.0.0.1,fork,reuseaddr',
                   'UNIX-CONNECT:/run/atr/atr.sock')
        for command in (task.dev_exec() if hasattr(task, 'dev_exec') else []):  # e.g. the bridge to a web proxy
            docker.run('exec', '-d', name, *command)
        launcher_spec = {
            'base_url': f'http://127.0.0.1:{CONTAINER_PORT}', 'token': token, 'model': model, 'harness': harness,
            'builtin_tools': builtin_tools, 'harness_options': harness_options,
            'prompt': prompt(task.name, runtime, protocol, setting, seconds), 'client_timeout_seconds': seconds, **route,
        }
        (output / 'prompt.txt').write_text(launcher_spec['prompt'])
        deadline = started + seconds
        if iterative:
            service = EvalServiceV63(task.name, docker, assets.controller, name, output, started, deadline)
            service.start(eval_dir / 'eval.sock')
        launch = (['/bin/sh', '-c', script] if script else
                  ['/opt/atr-venv/bin/python', '-c', LAUNCHER, json.dumps(launcher_spec)])
        with (output / 'cli.log').open('wb') as log:
            upstream_stream = ['--env', 'ATR_UPSTREAM_STREAM=1'] if model in UPSTREAM_STREAM else []
            client = subprocess.Popen([*docker.prefix, 'exec', *upstream_stream, name, *launch],
                                      stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            while True:
                try:
                    code = client.wait(timeout=1.0)
                    stop_reason = 'turn_completed' if code == 0 else 'harness_exited'
                    break
                except subprocess.TimeoutExpired:
                    formal = service is not None and service.final.is_set()
                    if formal or time.monotonic() >= deadline:
                        if service is not None:
                            service.end()
                        docker.pause(name)
                        client.kill()
                        client.wait(timeout=30)
                        code, stop_reason = None, 'formal_submission' if formal else 'development_deadline'
                        break
        stopped = time.monotonic()
        if service is not None:
            service.end()
        docker.pause(name)
        summary.update(exit_code=code, agent_stop_reason=stop_reason, development_seconds=stopped - started)
        eligible = stop_reason in ('turn_completed', 'development_deadline', 'formal_submission')
        try:
            manifest = freeze(assets.controller, docker, name, frozen_dir)
            summary.update(source_frozen=True, files=len(manifest['files']))
            status = 'verification_completed' if eligible else 'unmeasured'
        except assets.controller.SubmissionFailure as error:
            docker.remove(name)
            summary.update(source_frozen=False, freeze_error=str(error)[:300])
            status = 'invalid_submission' if eligible else 'unmeasured'
    except Exception as error:
        subprocess.run([*docker.prefix, 'rm', '--force', name], capture_output=True)
        summary.update(error=_failure_text(error), agent_stop_reason='infrastructure_error')
        status = 'unmeasured'
    finally:
        for process in reversed(processes):
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        if service is not None:
            summary['evaluations'] = service.records
            summary['test_submissions'] = sum(r['kind'] == 'test' for r in service.records)
            service.drain()
        if stop_dev_service is not None:
            stop_dev_service()
        attempt_marker.close()
    records = list((output / 'atr').rglob('events.jsonl'))
    requests = sum(1 for path in records for line in path.read_text().splitlines() if '"request"' in line)
    summary.update(task_status=summary.get('task_status', status), http_attempts=requests,
                   agent_eligible=status in ('verification_completed', 'invalid_submission'))
    if summary.get('source_frozen') and not (frozen_dir / 'source.tar').exists():
        summary.update(task_status='unmeasured', error='frozen archive missing')
    write(output / 'develop_result.json', summary)
    return summary
