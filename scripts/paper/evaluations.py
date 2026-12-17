"""Project trusted evaluation fields into a private, offline, appendable evidence set.

Only explicit grader products and score/control-plane records are inputs. In particular,
never follow paths embedded in records, instantiate a Store, or load a task or grader.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'var/paper/evaluations'
MAX_BYTES = 4 << 30
MAX_DOCUMENT = 48 << 20
MAX_VOLUME = 64 << 20  # uncompressed, including the line that closes a volume
STATES = ('done', 'failed', 'running', 'pending', 'held')
STAMP = r'\d{8}T\d{6}Z-[0-9a-f]{6}'
JOB = re.compile(fr'job-{STAMP}')
TASK = re.compile(r'[a-z][a-z0-9.-]{0,79}')
SUBMISSION = re.compile(fr'[a-z][a-z0-9.-]+-{STAMP}')
SUITE = re.compile(fr'suite-[a-z][a-z0-9.-]+-{STAMP}')
RUN = re.compile(fr'dev-[a-z][a-z0-9.-]+-{STAMP}')
VERSION = re.compile(r'v\d+(?:\.\d+)*')
ID = re.compile(r'[a-zA-Z0-9_][a-zA-Z0-9_.:+(),=-]{0,159}')
BAD = re.compile(
    r'(?i)(?:\bauth\b|authorization|password|secret|token|cookie|bearer|api[_-]?key|credential|'
    r'header|raw_(?:response|request)|prompt|stdout|stderr|debug|traceback|diagnostic|chain.of.thought|'
    r'(?:^|[-_.:/])(?:user|users|home|root|login|owner|host|env|email|log|logs|sk|ghp)(?:[-_.:/]|$))'
)


def symbol(value):
    """Identifiers, not free-form string redaction. Never accept a path component like '..'."""
    if isinstance(value, str) and ID.fullmatch(value) and '..' not in value and not BAD.search(value):
        return value
    return None


def category(value):
    """Allow split/cell labels (e.g. model/length and family · size), not filesystem paths."""
    if not isinstance(value, str) or not 0 < len(value) <= 160:
        return None
    # A SuiteSparse graph name, not an e-mail address. Losing the matrix
    # silently drops all three precision levels in both workload scenarios.
    if re.fullmatch(r'standard_[A-Za-z0-9]{1,16}_email-[A-Za-z0-9]{1,24}(?:_p(?:4|7|10)_k(?:1|16))?', value):
        return value
    pieces = re.split(' · |/', value)
    if len(pieces) <= 3 and all(symbol(p) for p in pieces):
        return value
    # WCO's generator uses family/dimension/regime/index; not a filesystem path.
    if (len(pieces) == 4 and symbol(pieces[0]) and pieces[1].isdecimal()
            and pieces[2] in ('tight', 'moderate') and pieces[3].isdecimal()):
        return value
    return None


def finite(v):
    return isinstance(v, (bool, int)) or (isinstance(v, float) and math.isfinite(v))


def numeric(v):
    if isinstance(v, str) and len(v) < 64:
        try:
            v = int(v) if v.isdecimal() else float(v)
        except ValueError:
            return None
    return v if finite(v) else None


# Grader messages may incorporate candidate exceptions, filenames and output. Never copy
# their text, even for an unrecognized case. This list is the entire output vocabulary.
REASONS = (
    ('accepted', r'^solved_verified$|^accepted$|^ok$'),
    ('host_isolation_lost', r'host_isolation_lost'),
    ('evaluation_cap', r'evaluation_cap|reached its cap|within the cap'),
    ('no_baseline', r'no_active_baseline|no baseline|no valid panel|not covered'),
    ('grading_job_failed', r'grading_job_failed|job_failed'),
    ('infrastructure', r'infrastructure|grading incomplete|runtime_error_by_env|evaluator.side'),
    ('invalid_archive', r'invalid_archive|invalid archive'),
    ('build', r'\bbuild|build_|compil|makefile'),
    ('memory_limit', r'memory.limit|memory.exceeded|out.of.memory|\boom\b|rss.limit'),
    ('cpu_limit', r'cpu.limit|cpu.time'),
    ('wall_limit', r'wall.limit|wall.time|wall.clock'),
    ('time_limit', r'time.limit|timeout|timed.out|deadline'),
    ('query_limit', r'query.budget|budget.exceed|query.limit|too many quer'),
    ('work_limit', r'work.budget|cycle.complex|work.limit'),
    ('skipped', r'skip|not.evaluated|not.run'),
    ('nonfinite', r'non.finite|nonfinite|\bnan\b|overflow|not finite'),
    ('numerical_error', r'numerical|inaccurate|residual|tolerance|accuracy|precision'),
    ('invalid_prediction', r'invalid.prediction|invalid.output'),
    ('wrong_answer', r'answer.mismatch|incorrect|wrong|mismatch|verification.failed'),
    ('protocol', r'protocol|malformed|unknown.op|parse.error'),
    ('exception', r'exception|traceback'),
    ('crash', r'crash|exit|signal|eof|killed|broken.pipe|closed.stdout'),
    ('missing', r'missing|required|not found|no such|incomplete'),
    ('invalid_submission', r'invalid.submission|submission.error|submission.failure'),
)
REASONS = [(name, re.compile(pat, re.I)) for name, pat in REASONS]


def reason(text):
    if not isinstance(text, str) or not text:
        return None
    return next((name for name, rx in REASONS if rx.search(text[:400])), 'other')


def fields(s):
    return set(s.split())


# Scalar has its own type policy; a key's presence on one list does not authorize a
# nested object, arbitrary string, or list at that key. No wildcard metadata passthrough.
NUM = fields("""
    n N k K d L M T m nnz size dimension length parent seed rank precision request_count steps
    time_limit_s time_limit_seconds wall_limit_s cpu_limit_s cpu_time_limit_seconds timeout_s
    evaluation_seconds cap_s case_limit_s limit_s limit memory_limit_mib memory_bytes memory_limit_bytes
    elapsed_sec elapsed_s elapsed_seconds seconds time_seconds wall_s wall_seconds cpu_s cpu_seconds
    peak_bytes peak_rss_mib peak_rss_bytes peak_rss_mb max_wall_s max_wall_seconds mean_wall_s
    mean_wall_seconds max_cpu_s max_cpu_fraction max_peak_bytes max_peak_rss_mib max_seconds
    candidate_seconds reference_time_seconds reference_seconds baseline_seconds penalized_seconds
    grading_wall_seconds job_exit_code exit_code returncode duration_s load_factor ratio mean p50 p95
    min max median sum total cases calls attempts count errors failures failed success successes
    ok valid passed wrong crash timeout invalid solved complete qualified aborted timed capped subset
    lower_is_better active valid_assessment completed reference provisional total_runs valid_runs
    total_cases valid_cases scored_cases valid_scored_cases evaluated_cases expected_cases cases_graded
    cases_passed cases_failed case_count not_evaluated unmeasured_cases sequences completed_steps
    repeats repetitions repeat repeat_id replicate replicates repeats_observed all_valid controls_valid
    anchors_ok panel_ok baseline_solved baseline_success_rate success_rate delta_vs_baseline
    score anchored_score paired_score score_complete package_score program_score theory_score
    formal_score public_score total_score raw raw_error per_group_raw_error weak strong weak_raw
    strong_raw weak_E strong_E G E U W P B V S R T E0 E50 p p_B p_b p0 p_0 g g_ref gain max_gain
    mc_gain G0 error loss accuracy speed_ratio accuracy_ratio relative_time geometric_relative_time
    valid_repeats failed_repeats valid_count passed_count duration_seconds budget queries queried
    step energy_loss relative_residual mean_energy_loss max_energy_loss fraction_energy_loss_le_1e_8
    fraction_residual_target_met hvp_calls hvp_vectors resource_compliant mean_time_limit_seconds
    sequence_hard_limit_seconds infrastructure_failure target_rtol memory_mib
    log10_rel_error rel_error abs_error e_floor normalized_rf mean_nrf missed_splits denominator
    mean_rmse rmse nmse mean_nmse err_frob2 lb_frob2 log10_excess f_hat f_init f_star subset_size
    log10_subopt smoothed_log_error M_bytes max_state_bytes log10_kappa kappa lmin lmax gamma_max
    n_coarse_max n_coarse num_levels work_units cycle_complexity op_complexity gap
    priority development_seconds requested_at_seconds finished_at_seconds t_s attempt test smoke
    archive_present checkpoint final source_frozen agent_eligible reviewers_agree lean_factor
    coupling_factor band coupling_gate time_limit status_code
    max_cpu_seconds cgroup_oom_kill container_exit_code container_oom_killed remote_session_seconds
    startup_seconds repeat_count all_repeats_valid reference_memory_bytes relative_time_overflow
    cpu_us worker_cpu_s cgroup_cpu_s outer_wall_s batch_timeout_s kernel_peak_rss_bytes
    max_output_bytes output_bytes output_present cgroup_peak_bytes sampled_cgroup_peak_bytes
    docker_oom memory_max swap_limit_bytes median_elapsed_seconds successful_status_counts
    max_hvp_calls mean_hvp_calls compliant_sequences expected_sequences mean_peak_rss_mib
    independent_loss rescore_abs_diff bound_ratio confidence covered error_bound e
    failure mean_loss raw_loss mean_nmse_uncapped possible_splits completed_cases n_leaves
    mean_ln_ratio_unclamped ln_ratio log_ratio scene_count scene_limit_s scenes scenes_below_bound
    accepted mse_ratio_geomean bound_mse mse rmse_0 rmse_45 rmse_90 rmse_135 grad_norm
    grad_norm_at_origin t_max queries_used eta_target operator_scale truth_qualified score_anchor
    score_r2 rep project_score score_fraction reward_fraction two_track full_cases concurrent_grades
    dev_load_slots score_vs_baseline time_ratio_min time_ratio_median time_ratio_max
    error_inf scaled_error threshold with_bound coverage median_bound_ratio instances
    memory restart refresh_every step_iterations mean_hvps hvps max_wall mean_wall max_rss
    eligible_for_private repeats_ok guard_hit max_effective_rank
""")
TEXT = fields("""
    id case_id case sequence family category group regime dataset scene cell stratum parent
    scenario precision role method track mother algorithm metric model slot isolation setting
    protocol task submission job suite baseline reference_suite candidate_suite panel_suite
    baseline_method status task_status exit_status score_status public_status outcome kind data
    split partition scope mode build scoring rule scoring_version version reference_version
    grade_task dev_run agent_stop_reason stop decision coupling process_status runtime_version
    eta_bucket truth_status measurement_scope fill_suite derived_from reused_from update refresh_every
""")
HASHES = fields("""
    source_sha256 runtime_lock_sha256 layout_sha256 paired_reference_sha256 seal_sha256
    public_sha256 implementation_sha256 runtime_sha256 data_fingerprint runtime_fingerprint
    archive_sha256 data_sha256 input_sha256 truth_sha256 reference_sha256 manifest_sha256
    prediction_sha256 output_sha256 sha256
""")
TIMES = fields('created_utc sealed_utc claimed_utc enqueued_utc finished_utc requeued_utc')
VECTORS = fields("""
    elapsed_seconds repetitions time_seconds score_ci ci95 times times_s repeat_times cpu_s
    wall_s peak_bytes repeat_times_seconds channel_rmse
""")
LABELS = fields("""
    case_ids missing_shards missing uncovered uncovered_cases failed_cells panel_dropped not_evaluated
    drop statuses failed_where_baseline_solved solved_where_baseline_failed rhs_categories flipped_cases
""")
OBJECTS = fields("""
    weak strong candidate reference metrics summary anchors score detail total raw result build
    public private program self_assessment scored rescored speed_ratio load_probe before after
    cpu_s peak_bytes elapsed_seconds wall_s failures process bounds anchors_r2 anchors_116
    configuration_checks cgroup_memory_before cgroup_memory_after two_track vs_gpca
    config winner base cg r1
""")
ROWS = fields('cases rows records runs paired_runs scene_rows per_case shards repeats weak strong feedback levels candidates')
MAPS = fields("""
    groups categories cells cell_sums families scene_rmse scene_statuses wins failures
    per_group_cells repeat_outcomes parts aggregates paired_aggregates case_results
    member_valid_cases winners rechecked_cases failed_cases members measured stratum_means memory_events
    mc_families tracks successful_status_counts counts coverage_by_confidence trials budgets repeats
""")


def clean_map(key, values, depth):
    data = {}
    for name, value in values.items():
        if not category(name):
            continue
        if key == 'failed_cases' and isinstance(value, str):
            data[name] = reason(value)
        elif isinstance(value, dict):
            data[name] = clean(value, depth + 1)
        elif finite(value) or value is None:
            data[name] = value
        elif key in ('cells', 'cell_sums') and isinstance(value, list) and len(value) == 2:
            data[name] = [numeric(x) for x in value]
        elif key in ('members', 'winners', 'scene_statuses', 'rechecked_cases') and symbol(value):
            data[name] = value
    return data


def clean(obj, depth=0):
    if not isinstance(obj, dict) or depth > 10:
        return {}
    out = {}
    for key, value in obj.items():
        if isinstance(value, dict):
            if key in MAPS:
                out[key] = clean_map(key, value, depth)
            elif key in OBJECTS:
                out[key] = clean(value, depth + 1)
        elif isinstance(value, list):
            if key in VECTORS:
                out[key] = [numeric(x) for x in value]
            elif key in LABELS:
                out[key] = [v for v in value if category(v)]
            elif key in ROWS:
                out[key] = [clean(v, depth + 1) for v in value if isinstance(v, dict)]
        elif key in ('reason', 'termination_reason', 'aborted') or (key == 'error' and isinstance(value, str)):
            if code := reason(value):
                out[key + '_code'] = code
        elif key in HASHES:
            if isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value):
                out[key] = value
        elif key in TIMES:
            if isinstance(value, str) and re.fullmatch(r'\d{4}-\d\d-\d\dT[0-9:.+Z-]{8,28}', value):
                out[key] = value
        elif key in TEXT and isinstance(value, str):
            if category(value):
                out[key] = value
        elif key in NUM and (value is None or finite(value)):
            out[key] = value
    return out


def select(obj, keys):
    return {k: obj[k] for k in keys.split() if k in obj}


def verdict(obj):
    statuses = {obj.get(k) for k in ('status', 'exit_status', 'outcome', 'task_status', 'score_status')}
    if statuses & {'unmeasured', 'infrastructure_failure', 'evaluation_error', 'runtime_error_by_env',
                   'infrastructure_error', 'no_baseline', 'deadline_during_evaluation'}:
        return 'unmeasured'
    if statuses & {'invalid_submission', 'submission_failure', 'submission_error', 'invalid_archive'}:
        return 'invalid_submission'
    if finite(obj.get('score')) or statuses & {'ok', 'passed', 'valid'}:
        return 'measured'
    return 'unknown'


@lru_cache(maxsize=32768)
def safe_parent(base):
    if base == base.parent:
        return True
    return safe_parent(base.parent) and not base.is_symlink()


def content(path):
    """Only called with fixed filenames or identifiers validated against a source grammar."""
    if not safe_parent(path.parent):
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return None
            if info.st_size > MAX_DOCUMENT:
                raise ValueError('large artifact')
            return stream.read(info.st_size + 1)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError:
        if path.is_symlink():
            return None
        raise


# Some grader JSON documents mix measurements with e.g. a captured tail or a
# user-controlled diagnostics object. Skip these byte spans *before* JSON decoding.
# The typed field projection above is still mandatory for all emitted structures.
SKIP = re.compile(
    rb'(?<!\\)"(?:stderr|stdout|log_tail|headers?|credentials?|token|api_key|password|secret|'
    rb'diagnostics|debug|thought|prompt|authorization|messages?|responses?|runtime_identity|'
    rb'output_capture|requests?|concurrent_leases_at_(?:start|end)|environment|'
    rb'placement|command|cwd|owner|user|worker|notes?_md|note|review|files|solver_errors|'
    rb'error_detail|file|input|report|path|truth)"\s*:\s*', re.I
)
JSON_STR = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"')
TOKEN = re.compile(rb'[\[\]{}"]')


def end_value(blob, start):
    if blob[start:start + 1] == b'"':
        m = JSON_STR.match(blob, start)
        if not m:
            raise ValueError('invalid string')
        return m.end()
    if blob[start:start + 1] not in (b'[', b'{'):
        return re.compile(rb'[^,}\]]*').match(blob, start).end()
    depth, pos = 1, start + 1
    while depth:
        m = TOKEN.search(blob, pos)
        if not m:
            raise ValueError('incomplete record')
        pos = m.end()
        if m[0] == b'"':
            pos = end_value(blob, m.start())
        else:
            depth += 1 if m[0] in (b'{', b'[') else -1
    return pos


def project_json(blob):
    result, pos = [], 0
    while match := SKIP.search(blob, pos):
        result.extend((blob[pos:match.start()], b'"_":null'))
        pos = end_value(blob, match.end())
    return json.loads(b''.join([*result, blob[pos:]]) if result else blob)


def load(path, errors, expected=dict):
    try:
        data = content(path)
        if data is None:
            return expected()
        obj = project_json(data)
        if isinstance(obj, expected):
            return obj
        errors['shape'] += 1
    except (ValueError, RecursionError, OSError):
        errors['unreadable'] += 1
    return expected()


def dirs(base):
    if not safe_parent(base) or not base.is_dir():
        return []
    with os.scandir(base) as items:
        return sorted(Path(p.path) for p in items if p.is_dir(follow_symlinks=False))


def files(base):
    if not safe_parent(base) or not base.is_dir():
        return []
    with os.scandir(base) as items:
        return sorted(Path(p.path) for p in items if p.is_file(follow_symlinks=False))


def stores(root=ROOT):
    return [p for p in dirs(root / 'var/stores') if p.name.startswith('store') and symbol(p.name)]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


INDEX = """type store split task version protocol model setting attempt dev_run test submission suite
job_id state kind status measurement score raw_error weak strong baseline case_rows passed failed
repeat_rows sequence_details step_rows method source_sha256 file volume line""".split()


class Archive:
    """One row per logical object. A volume never splits a job or an IHVP run."""
    def __init__(self, directory, budget, since):
        self.out, self.budget = directory, budget
        self.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.started, self.since = utc(), since
        self.gz = None
        self.volumes = []
        self.indices = []
        self.stats = Counter()
        self.errors = Counter()
        self.grouped = defaultdict(Counter)
        self.counts = Counter()
        self.states = Counter()
        self.unmeasured_direct = set()
        self.total = 0
        self.volume_rows = self.raw = 0

    def reserve(self, n):
        if self.total + n > self.budget:
            raise RuntimeError('budget exceeded')

    def close_volume(self):
        if self.gz is None:
            return
        self.gz.close()
        self.gz = None
        self.stream.close()
        size = self.temp.stat().st_size
        if size >= 80 << 20:
            raise RuntimeError('volume too large')
        self.reserve(size)
        self.total += size
        self.temp.replace(self.out / self.name)
        self.volumes.append(dict(file=self.name, bytes=size, uncompressed=self.raw,
                                 rows=self.volume_rows, sha256=digest(self.out / self.name)))
        self.volume_rows = self.raw = 0

    def write(self, row):
        # A historical curve can have a numerical score from a partial set of
        # sequences despite the direct grader's explicit infrastructure verdict.
        if row.get('direct_id') and (row['store'], row['direct_id']) in self.unmeasured_direct:
            row = dict(row, measurement='unmeasured', measurement_basis='direct_infrastructure_failure')
            if finite(row.get('score')):
                row['recorded_score'] = row.pop('score')
                self.stats['excluded_score_records'] += 1
                if row['type'] == 'direct':
                    self.stats['direct_infra_conflicts'] += 1
        data = encode(row)
        if len(data) > MAX_VOLUME:
            raise RuntimeError('record too large')
        if self.raw + len(data) > MAX_VOLUME:
            self.close_volume()
        if self.gz is None:
            self.reserve(80 << 20)
            self.name = f'evidence-{len(self.volumes) + 1:04d}.jsonl.gz'
            self.temp = self.out / (self.name + '.partial')
            self.stream = self.temp.open('xb')
            self.gz = gzip.GzipFile(filename='', fileobj=self.stream, mode='wb', compresslevel=4, mtime=0)
        self.gz.write(data)
        self.raw += len(data)
        self.volume_rows += 1
        objtype = row['type']
        self.counts[objtype] += 1
        if objtype == 'job':
            self.states[row['state']] += 1
        group = self.grouped[row['store'], row['split'], row['task'], objtype]
        group['records'] += 1
        if finite(row.get('score')):
            group['with_score'] += 1
        for field in ('case_rows', 'passed', 'failed', 'repeat_rows', 'sequence_details', 'step_rows'):
            if field in row:
                group[field] += row[field]
                if objtype in ('job', 'direct'):
                    self.stats[field] += row[field]
        self.indices.append([row.get(k) for k in INDEX[:-2]] + [self.name, self.volume_rows])

    def write_csv(self, name, header, rows):
        buf = io.StringIO(newline='')
        writer = csv.writer(buf, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)
        data = buf.getvalue().encode()
        self.reserve(len(data))
        self.total += len(data)
        with (self.out / name).open('xb') as stream:
            stream.write(data)
        return dict(file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

    def finish(self, names):
        self.close_volume()
        cols = 'records with_score case_rows passed failed repeat_rows sequence_details step_rows'.split()
        tables = [
            self.write_csv('index.csv', INDEX, self.indices),
            self.write_csv('coverage.csv', ['store', 'split', 'task', 'type', *cols],
                           ([*k, *(v[c] for c in cols)] for k, v in sorted(self.grouped.items()))),
        ]
        manifest = dict(schema='paper-evaluations-v1', started_utc=self.started, finished_utc=utc(),
                        since_utc=self.since, stores=names, counts=self.counts, queue_states=self.states,
                        stats=self.stats, errors=self.errors, volumes=self.volumes, tables=tables,
                        payload_bytes=self.total)
        data = encode(manifest)
        self.reserve(len(data))
        with (self.out / 'manifest.partial').open('xb') as stream:
            stream.write(data)
        (self.out / 'manifest.partial').replace(self.out / 'manifest.json')
        return manifest


def verify(out, visit=None):
    """Validate the manifest, member hashes, gzip CRCs, counts and size ceilings."""
    manifest = json.loads((out / 'manifest.json').read_bytes())
    counts, size = Counter(), 0
    for entry in manifest['volumes'] + manifest['tables']:
        name = entry['file']
        if not re.fullmatch(r'evidence-\d+\.jsonl\.gz|index\.csv|coverage\.csv', name):
            raise ValueError('invalid member')
        path = out / name
        if path.is_symlink() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError('checksum mismatch')
        size += entry['bytes']
        if name.endswith('.gz'):
            n = raw = 0
            with gzip.open(path, 'rb') as stream:
                for line in stream:
                    if any(marker in line for marker in (b'/home/', b'/root/', b'/Users/', b'/data/workspace/',
                                                         b'://', b'"headers":', b'"api_key":', b'"log_tail":',
                                                         b'"diagnostics":', b'"stderr":', b'"stdout":', b'"owner":',
                                                         b'"command":', b'"prompt":', b'"messages":', b'"password":')):
                        raise ValueError('unexpected private field')
                    row = json.loads(line)
                    counts[row['type']] += 1
                    if visit:
                        visit(row)
                    n += 1
                    raw += len(line)
            if n != entry['rows'] or raw != entry['uncompressed'] or entry['bytes'] >= 80 << 20:
                raise ValueError('volume mismatch')
    if size != manifest['payload_bytes'] or size > MAX_BYTES or counts != manifest['counts']:
        raise ValueError('coverage mismatch')
    return manifest


def compact(obj):
    """Remove duplicated row arrays, keeping the grader's reported counts and cell sums."""
    subset = {k: v for k, v in obj.items() if k not in ('parts', 'summary', 'aggregates', 'paired_aggregates')
              and not (k in ROWS and isinstance(v, list))}
    if isinstance(subset.get('raw'), dict):
        subset['raw'] = select(subset['raw'], 'kind status outcome reason exit_status score valid_runs total_runs')
    return clean(subset)


def as_dict(obj):
    return obj if isinstance(obj, dict) else {}


def case_counts(cases):
    passed = failed = 0
    reasons = Counter()
    for row in cases:
        ok = next((row[k] for k in ('success', 'valid', 'ok', 'complete', 'solved')
                   if isinstance(row.get(k), bool)), None)
        status = row.get('status')
        if ok is None and status:
            ok = status in ('ok', 'passed', 'accepted', 'success')
        if ok is True:
            passed += 1
        elif ok is False:
            failed += 1
            reasons[row.get('reason_code') or row.get('error_code') or status or 'unspecified'] += 1
    return dict(case_rows=len(cases), passed=passed, failed=failed, failure_types=dict(reasons))


def ihvp_records(base, errors):
    """Grader per-step quantities only; in particular no solver-provided diagnostics."""
    run = base / 'run'
    metadata = load(run / 'run_manifest.json', errors)
    manifest = clean(select(metadata, 'runtime_fingerprint data_fingerprint repeats cases full_cases scope'))
    source_hash = as_dict(metadata.get('sources')).get('candidate')
    manifest.update(clean({'source_sha256': source_hash}))
    records = []
    for path in files(run):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+__(?:candidate|cold_cg|lbfgs_pcg)__r\d+\.json', path.name):
            continue
        raw = load(path, errors)
        if not raw:
            continue
        rec = clean(select(raw, """
            case method repeat status raw_error reason valid resource_compliant termination_reason
            dimension steps wall_seconds peak_rss_mib mean_energy_loss max_energy_loss
            fraction_energy_loss_le_1e_8 fraction_residual_target_met completed_steps hvp_calls
            mean_time_limit_seconds sequence_hard_limit_seconds memory_limit_mib seed
            infrastructure_failure target_rtol runtime_fingerprint data_fingerprint
        """))
        rec['steps_data'] = [clean(select(r, 'step completed hvp_vectors energy_loss relative_residual'))
                             for r in raw.get('records') or [] if isinstance(r, dict)]
        records.append(rec)
    return dict(manifest=manifest, sequences=records, sequence_details=len(records),
                step_rows=sum(len(r['steps_data']) for r in records))


def trajectory(base, errors):
    verifier = base / 'verifier'
    receipt = load(verifier / 'receipt.json', errors)
    rows = receipt.get('cases') or []
    if not rows:  # interrupted verifiers can still have committed cases
        for line in (content(verifier / 'cases.jsonl') or b'').splitlines():
            try:
                rows.append(project_json(line))
            except ValueError:
                errors['partial_trajectory'] += 1
    return rows, clean(select(receipt, 'status wall_s cgroup_peak_bytes manifest_sha256'))


def scenes(base, errors):
    data = content(base / 'per_scene.csv')
    if not data:
        return []
    try:
        return [{k: numeric(v) if k in NUM else v for k, v in row.items()
                 if k in NUM or k in ('scene', 'dataset', 'status', 'reason')}
                for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig')))]
    except (ValueError, csv.Error):
        errors['scene_csv'] += 1
        return []


def operator_part(task, base, metrics, errors):
    summary = load(base / 'summary.json', errors)
    part = dict(metrics=compact(metrics), summary=compact(summary))
    cases = next((summary[k] for k in ('rows', 'per_case', 'scene_rows', 'records', 'cases')
                  if isinstance(summary.get(k), list)), [])
    if task.startswith('trajectory-covariance'):
        cases, part['receipt'] = trajectory(base, errors)
    elif task.startswith('fluorescence-deconvolution'):
        cases = load(base / 'records.json', errors, list) or cases
    elif task.startswith('polarization-demosaicking'):
        cases = scenes(base, errors) or cases
    elif task.startswith('ihvp-sequence'):
        part.update(ihvp_records(base, errors))
    elif task.startswith('galaxy-gravity') and cases:
        # Galaxy's records are individual calls. Count the cases, not the calls.
        part['runs'] = [clean(r) for r in cases]
        part['repeat_rows'] = len(cases)
        by_case = as_dict(as_dict(summary.get('strata')).get('by_case'))
        cases = metrics.get('cases') if isinstance(metrics.get('cases'), list) else [
            {**as_dict(v), 'case': k} for k, v in by_case.items()]
        if not cases:
            calls = defaultdict(list)
            for rec in part['runs']:
                calls[rec.get('case')].append(rec)
            cases = [dict(case=k, complete=all(v.get('status') == 'ok' for v in vs)) for k, vs in calls.items()]
    if not cases:
        cases = metrics.get('rows') or []
        if not cases and isinstance(metrics.get('cases'), list):
            cases = metrics['cases']
    part['cases'] = [clean(r) for r in cases]
    part.update(case_counts(part['cases']))
    if 'repeat_rows' not in part:
        part['repeat_rows'] = sum(len(c.get('repetitions', [])) for c in part['cases']
                                  if isinstance(c.get('repetitions'), list))
    return part


def exp_parts(grade, metrics, errors):
    parts = {}
    methods = as_dict(metrics.get('parts'))
    if not methods:
        methods = {'candidate': metrics, **{p.name: {} for p in dirs(grade / 'panel') if symbol(p.name)}}
    for method, source in methods.items():
        if not symbol(method):
            continue
        base = grade if method == 'candidate' else grade / 'panel' / method
        result = load(base / 'evaluation.json', errors)
        for name, prefix in [(method, ''), ('paired_reference', 'paired_')]:
            aggregates = source.get(prefix + 'aggregates') or result.get(prefix + 'aggregates') or {}
            runs = result.get(prefix + 'runs') or []
            if not aggregates and not runs and (prefix or not source):
                continue
            rows = [dict(clean(v), id=k) for k, v in aggregates.items() if category(k)]
            safe_runs = [clean(r) for r in runs]
            parts[name] = dict(metrics=compact(source) if not prefix else {}, cases=rows,
                               runs=safe_runs, repeat_rows=len(runs), **case_counts(rows))
    return parts


def conic_part(grade, metrics, errors):
    summary = metrics.get('summary') or load(grade / 'verifier/summary.json', errors)
    cases = [clean(c) for c in (summary.get('cases') or metrics.get('cases') or [])]
    reported = sum(c.get('repeats_observed', len(c.get('elapsed_seconds') or [])) for c in cases)
    return dict(summary=compact(summary), cases=cases, repeat_rows=reported, **case_counts(cases))


def conic_runs(base, errors):
    runs = []
    for kind in ('verifier', 'partial-verifier'):
        for case in dirs(base / kind / 'cases'):
            for repeat in dirs(case):
                if not re.fullmatch(r'repeat-\d+', repeat.name):
                    continue
                raw = load(repeat / 'record.json', errors)
                if raw:
                    runs.append(dict(clean(raw), partial=kind.startswith('partial')))
    return runs


def task_version(task):
    version = task.rsplit('-', 1)[-1]
    return version if VERSION.fullmatch(version) else None


def store_split(store):
    return 'public' if store.startswith('store-public') else 'private'


def context(store, task, record_type, **attrs):
    return dict(type=record_type, store=store, task=task, version=task_version(task), split=store_split(store)) | attrs


def extract_score(row, data):
    candidate = as_dict(data.get('candidate'))
    rescored = as_dict(data.get('rescored'))
    src = {**candidate, **data, **rescored}
    score = data.get('score')
    if finite(score):
        row['score'] = score
    for name in ('per_group_raw_error', 'p', 'raw_error', 'gain', 'relative_time', 'success_rate'):
        if finite(src.get(name)):
            row['raw_error'] = src[name]
            row['raw_metric'] = name
            break
    if baseline := symbol(src.get('baseline')):
        row['baseline'] = baseline
    for role, p in (('weak', 'p0'), ('strong', 'p_B')):
        anchor = as_dict(src.get('anchors')).get(role, src.get(p, src.get(role + '_raw', src.get(role))))
        if isinstance(anchor, dict):
            anchor = anchor.get('raw_error', anchor.get('raw'))
        if finite(anchor):
            row[role] = anchor


def summarize_parts(row):
    parts = row['parts']
    for key in ('case_rows', 'passed', 'failed', 'repeat_rows', 'sequence_details', 'step_rows'):
        row[key] = sum(part.get(key, 0) for part in parts.values())
    splits = set()
    for name, part in parts.items():
        info = {**part.get('summary', {}), **part.get('metrics', {})}
        if name in ('weak', 'strong') and finite(info.get('raw_error')):
            row[name] = info['raw_error']
        for key in ('data', 'scope', 'split', 'partition'):
            if info.get(key) in ('private', 'formal', 'scored', 'held-out'):
                splits.add('private')
            elif info.get(key) in ('feedback', 'public', 'public-feedback', 'public-dev', 'public_all'):
                splits.add('public')
    if len(splits) == 1:
        split = splits.pop()
        if split != row['split']:
            row['store_split'] = row['split']
            row['split'] = split
    elif len(splits) > 1:
        row['split'] = 'mixed'
    candidate = parts.get('candidate', {})
    info = {**candidate.get('summary', {}), **candidate.get('metrics', {})}
    if finite(info.get('raw_error')):
        row['raw_error'] = info['raw_error']
        row['raw_metric'] = 'raw_error'


def job_record(item):
    store, job_id, state, queue, base, sub, shard = item
    errors = Counter()
    result = clean(load(base / 'result.json', errors))
    metrics = load(base / 'grade/metrics.json', errors)
    score = clean(load(base / 'score.json', errors))
    task = queue.get('task') or result.get('task') or shard.get('task') or 'unknown'
    row = context(store.name, task, 'job', job_id=job_id, state=state, queue=queue, result=result,
                  metrics=compact(metrics), scoring=score, parts={})
    row.update(select({**result, **queue}, 'submission suite kind status source_sha256'))
    row.update(select(sub, 'dev_run test model setting protocol attempt'))
    row.update(shard)
    if base.name != job_id or base.parent.name == 'superseded':
        row['attempt_id'] = base.name
    grade = base / 'grade'
    parts = as_dict(metrics.get('parts'))
    if task.startswith('conic'):
        row['parts']['candidate'] = conic_part(grade, metrics, errors)
    elif task.startswith('exponential'):
        row['parts'] = exp_parts(grade, metrics, errors)
        manifest = load(grade / 'shard-manifest.json', errors)
        if manifest:
            row['case_definitions'] = [clean(c) for c in manifest.get('cases', [])]
    else:
        for name in ('candidate', 'weak', 'strong'):
            if name in parts or (grade / name).is_dir():
                row['parts'][name] = operator_part(task, grade / name, as_dict(parts.get(name)), errors)
    summarize_parts(row)
    part = row['parts'].get('candidate') or {}
    src = {**part.get('summary', {}), **part.get('metrics', {}), **as_dict(row['metrics'].get('raw'))}
    row['measurement'] = verdict(score) if score else verdict(src)
    if row['measurement'] == 'unknown':
        row['measurement'] = 'measured' if row['case_rows'] else verdict(queue)
    if state in ('pending', 'held', 'running'):
        row['measurement'] = 'unfinished'
    elif state in ('failed', 'abandoned') or verdict(queue) == 'unmeasured':
        row['measurement'] = 'unmeasured'
    elif verdict(queue) == 'invalid_submission':
        row['measurement'] = 'invalid_submission'
    extract_score(row, {**select(row['metrics'], 'success_rate'), **(score or select(queue, 'score'))})
    if row['measurement'] == 'unmeasured':
        row.pop('score', None)
    if row.get('status') == 'pilot_success_rate':
        # The historical unanchored conic pilot stored p in a field called score.
        row['raw_metric'] = 'success_rate'
        row['raw_error'] = row.pop('score', row.get('raw_error'))
    return row, errors


def bounded_map(pool, fn, items):
    """Bound memory and file descriptors; threads overlap disk I/O on the one lease."""
    from collections import deque
    pending = deque()
    for item in items:
        pending.append(pool.submit(fn, item))
        if len(pending) >= 12:
            yield pending.popleft().result()
    for future in pending:
        yield future.result()


def origin(meta):
    setting = meta.get('origin')
    if setting in ('reference', 'archive', 'manual', 'agent', 'scale-snapshot', 'dual-tts',
                   'v6.3 test', 'public-eval', 'exponential panel r2 member', 'exponential panel r3 member',
                   'exponential panel r4 member'):
        return setting
    return 'other'


def submission_record(path):
    errors = Counter()
    meta = load(path / 'meta.json', errors)
    store = path.parent.parent.name
    data = clean(select(meta, """
        task model protocol setting smoke kind status score score_status created_utc dev_run
        source_sha256 runtime_lock_sha256 test t_s public_score attempt reason
    """))
    task = data.pop('task', None) or path.name.rsplit('-', 2)[0]
    row = context(store, task, 'submission', submission=path.name, origin=origin(meta), **data)
    # A public evaluation has its own submission, not the eventual final. Accept
    # only the machine-generated label shape; never expose arbitrary labels.
    if row['origin'] in ('v6.3 test', 'public-eval'):
        match = re.fullmatch(fr'({RUN.pattern}) test (\d+)', meta.get('label') or '')
        if match:
            row.update(dev_run=match[1], test=int(match[2]))
    elif row['origin'] in ('scale-snapshot', 'dual-tts'):
        if RUN.fullmatch(meta.get('run') or ''):
            row['dev_run'] = meta['run']
        if match := re.fullmatch(r'test-(\d+)', str(meta.get('test'))):
            row['test'] = int(match[1])
    elif row['origin'] in ('exponential panel r2 member', 'exponential panel r3 member', 'exponential panel r4 member'):
        row['method'] = symbol(meta.get('label'))
    if row.get('dev_run') and not RUN.fullmatch(row['dev_run']):
        row.pop('dev_run')
    dev = as_dict(meta.get('development'))
    row['development'] = clean(select(dev, """
        task_status exit_status agent_stop_reason development_seconds wall_seconds job_exit_code
        agent_eligible source_frozen exit_code
    """))
    row['tests'] = [clean(select(e, 'n kind status score requested_at_seconds finished_at_seconds exit_code'))
                    for e in dev.get('evaluations') or [] if isinstance(e, dict) and e.get('kind') == 'test']
    row['measurement'] = verdict(row | row['development'])
    if row['measurement'] == 'unmeasured':
        row.pop('score', None)
    return row, errors


def feedback_record(item):
    path, sub = item
    errors = Counter()
    report = load(path / 'report/report.json', errors)
    data = clean(report)
    run = path.parent.parent.name
    task = data.get('task') or run[4:].rsplit('-', 2)[0]
    row = context(path.parents[3].name, task, 'feedback', dev_run=run, test=int(path.name[5:]),
                  split='public', report=data, measurement=verdict(data))
    row.update(select(sub, 'model setting protocol'))
    if 'submission' in sub:
        row['final_submission'] = sub['submission']
    row.update(select(data, 'status score suite submission'))
    if not data:
        row['measurement'] = 'missing_report'
    if row['measurement'] == 'unmeasured':
        row.pop('score', None)
    return row, errors


def suite_records(store, subs, errors):
    suites = defaultdict(dict)
    for path in files(store / 'suites'):
        sid = path.name.split('.report.json')[0] if path.name.endswith('.report.json') else path.stem
        if path.suffix != '.json' or not SUITE.fullmatch(sid):
            continue
        doc = clean(load(path, errors))
        suites[sid]['report' if path.name.endswith('.report.json') else 'plan'] = doc
    for sid, docs in sorted(suites.items()):
        data = docs.get('plan') or docs.get('report') or {}
        row = context(store.name, data.get('task', 'unknown'), 'suite', suite=sid, **docs)
        row.update(select(data, 'submission reference created_utc'))
        row.update(select(subs.get(row.get('submission'), {}), 'dev_run test model setting protocol'))
        report = docs.get('report') or {}
        row.update(select(report, 'complete successes cases_graded success_rate'))
        if report.get('cases'):
            row.update(case_counts(report['cases']))
        yield row


def baseline_records(store, errors):
    for folder in ('baselines', 'baselines-archive'):
        for task in dirs(store / folder):
            if not TASK.fullmatch(task.name):
                continue
            pointer = (content(task / 'ACTIVE') or b'').strip()
            for directory in dirs(task):
                if not symbol(directory.name):
                    continue
                doc = clean(load(directory / 'baseline.json', errors))
                if not doc:
                    continue
                row = context(store.name, doc.get('task', task.name), 'baseline', evidence=doc,
                              baseline=directory.name, active=pointer == directory.name.encode(),
                              archive=folder == 'baselines-archive')
                row.update(select(doc, 'qualified created_utc'))
                row['job_id'] = doc.get('job')
                metrics = as_dict(doc.get('metrics'))
                extract_score(row, metrics | as_dict(metrics.get('parts')))
                if report := load(directory / 'evaluation.json', errors):
                    row['evaluation'] = clean(report)
                yield row
    for path in files(store / 'public-baselines'):
        if path.suffix != '.json' or not symbol(path.name):
            continue
        doc = clean(load(path, errors))
        task = doc.get('task', path.stem)
        row = context(store.name, task, 'public_baseline', evidence=doc, job_id=doc.get('job'),
                      baseline=path.stem, active=path.stem == task, split='public')
        row.update(select(doc, 'suite provisional reference_version'))
        extract_score(row, doc)
        yield row
    for path in files(store / 'r2-tuning'):
        if not re.fullmatch(r'[-a-zA-Z0-9_.]+-rep\d+\.json', path.name) or not symbol(path.stem):
            continue
        doc = load(path, errors)
        data = clean(select(doc, 'suite submission rep total categories missing_shards'))
        data['cases'] = clean_map('cases', as_dict(doc.get('cases')), 0)
        yield context(store.name, 'conic', 'tuning', method=path.stem, evidence=data,
                      **select(data, 'suite submission'))
    for path in files(store / 'interference'):
        if path.suffix == '.json' and SUBMISSION.fullmatch(path.stem):
            doc = clean(load(path, errors))
            yield context(store.name, doc.get('task', 'unknown'), 'interference', evidence=doc,
                          method=path.stem)


def newer(since, *paths):
    if since is None:
        return True
    for path in paths:
        try:
            if safe_parent(path.parent) and path.lstat().st_mtime >= since:
                return True
        except FileNotFoundError:
            continue
    return False


def job_items(store, subs, shards, since, errors, refresh_exponential=False):
    locations = {}
    # In a live store a worker can move a pending job between scans. A terminal
    # record takes precedence over the pre-rename snapshot, not the reverse.
    for state in reversed(STATES):
        for path in files(store / 'jobs' / state):
            if path.suffix == '.json' and JOB.fullmatch(path.stem):
                locations[path.stem] = path
    extra = []
    for folder in ('results', 'superseded'):
        for path in dirs(store / folder):
            match = re.fullmatch(fr'({JOB.pattern})(?:\.abandoned-\d+)?', path.name)
            if not match:
                continue
            if folder == 'superseded':
                extra.append((match[1], 'superseded', path))
            elif match[1] != path.name:
                extra.append((match[1], 'abandoned', path))
            else:
                locations.setdefault(path.name, None)
    for jid in shards:
        locations.setdefault(jid, None)
    def refresh(jid):
        return refresh_exponential and shards.get(jid, {}).get('task', '').startswith('exponential')

    for jid, path in sorted(locations.items()):
        state = path.parent.name if path else 'result_only'
        base = store / 'results' / jid
        if not refresh(jid) and state not in ('pending', 'running', 'held') and not newer(
                since, path or base, base / 'result.json', base / 'score.json', base / 'grade/metrics.json'):
            continue
        queue = clean(load(path, errors)) if path else {}
        if path and not queue:
            for status in STATES:
                queue = clean(load(store / 'jobs' / status / path.name, errors))
                if queue:
                    state = status
                    break
        shard = shards.get(jid, {})
        sub = subs.get(queue.get('submission') or shard.get('submission'), {})
        yield store, jid, state, queue, base, sub, shard
    for jid, state, path in extra:
        if refresh(jid) or newer(since, path, path / 'result.json', path / 'score.json'):
            lineage = {}
            if locations.get(jid):
                queue = clean(load(locations[jid], errors))
                lineage = select(queue, 'task submission suite kind')
                lineage.update(select(subs.get(queue.get('submission'), {}), 'dev_run test model protocol setting'))
                lineage['version'] = task_version(queue.get('task', 'unknown'))
            yield store, jid, state, {}, path, {}, lineage | shards.get(jid, {})


def direct_items(store, since):
    for family in ('ihvp-v4', 'ihvp-v3-replay'):
        base = store / family
        roots = [base]
        for tuning in ('r2-tuning', 'r3-tuning'):
            roots.append(base / tuning)
            roots.extend(p for p in dirs(base / tuning) if re.fullmatch(r'(rev|v)\d+', p.name))
        for root in roots:
            for path in dirs(root):
                if not symbol(path.name) or not re.search('-(?:public(?:_all)?|private)(?:-incomplete-\\d+)?$', path.name):
                    continue
                if newer(since, path, path / 'summary.json', path / 'run'):
                    yield store, family, path


def direct_record(item):
    store, family, path = item
    errors = Counter()
    task = 'ihvp-sequence-v4' if family == 'ihvp-v4' else 'ihvp-sequence-v3'
    split = 'private' if '-private' in path.name else 'public'
    name = re.split(r'-(?:public(?:_all)?|private)(?:-incomplete-\d+)?$', path.name)[0]
    role = 'weak' if name in ('cg', 'cg-r2') else 'strong' if name in ('lbfgs', 'lbfgs-r2') else 'candidate'
    row = context(store.name, task, 'direct', split=split, method=name, direct_id=str(path.relative_to(store)),
                  parts={role: operator_part(task, path, {}, errors)})
    part = row['parts'][role]
    row['status'] = part['summary'].get('status')
    row['measurement'] = verdict(part['summary']) if part['summary'] else 'incomplete'
    row['source_sha256'] = part['manifest'].get('source_sha256')
    if SUBMISSION.fullmatch(name):
        row['submission'] = name
    summarize_parts(row)
    if finite(part['summary'].get('raw_error')):
        row['raw_error'] = part['summary']['raw_error']
        row['raw_metric'] = 'raw_error'
    return row, errors


CELL = re.compile(r'([a-zA-Z0-9_.-]+)-(single|iterative)-(\d{1,4})')
MODEL = re.compile(r'(?:gpt|claude|hy|intern|qwen|kimi|minimax|glm|deepseek|gemini|grok|o[134]|'
                   r'doubao|muse|mistral|llama|codex|hunyuan)[a-zA-Z0-9_.-]*', re.I)


def board_groups(path, errors):
    """Only the result_groups array of a published task is evaluation evidence."""
    try:
        blob = content(path)
        if blob and (match := re.search(rb'"result_groups"\s*:\s*(?=\[)', blob)):
            return project_json(blob[match.end():end_value(blob, match.end())])
    except (ValueError, OSError, RecursionError):
        errors['board'] += 1
    return []


def board_records(family, registered, errors):
    for group in board_groups(family / 'meta.json', errors):
        protocol = symbol(group.get('protocol'))
        version = symbol(group.get('version'))
        for rec in group.get('results', []):
            model = symbol(rec.get('model'))
            if not model or not MODEL.fullmatch(model):
                continue
            store = (rec.get('store') or '').split('/')[-1]
            if store not in registered:
                store = 'published'
            sub = rec.get('submission') or ''
            sub = sub if SUBMISSION.fullmatch(sub) else None
            task = sub.rsplit('-', 2)[0] if sub else family.name
            row = context(store, task, 'published', submission=sub, model=model, family=family.name,
                          protocol=symbol(rec.get('protocol')) or protocol, version=version)
            setting = {'单轮': 'single', '迭代': 'iterative'}.get(rec.get('setting'), rec.get('setting'))
            if setting in ('single', 'iterative'):
                row['setting'] = setting
            row.update(clean(select(rec, """
                attempt score program_score theory_score status baseline raw_error lean_factor
                coupling_factor coupling_gate band P B V G T
            """)))
            row['measurement'] = verdict(row) if row.get('score') is not None else 'unmeasured'
            yield row


def score_link(row, data, suites, subs):
    sid = data.get('candidate_suite') or data.get('suite') or row.get('suite')
    if SUITE.fullmatch(sid or ''):
        row['suite'] = sid
        row.update(select(suites.get(sid, {}), 'submission task dev_run test'))
    sub = data.get('submission')
    if SUBMISSION.fullmatch(sub or ''):
        row['submission'] = sub
    job = data.get('job') or data.get('id')
    if JOB.fullmatch(job or ''):
        row['job_id'] = job
    row.update(select(subs.get(row.get('submission'), {}), 'dev_run task source_sha256 test'))
    row.update(select(data, 'status'))
    row['scoring'] = data
    row['measurement'] = verdict(data)
    if row['measurement'] == 'unknown':
        row['measurement'] = verdict(as_dict(data.get('candidate')))
    extract_score(row, data)
    if row['measurement'] == 'unmeasured':
        row.pop('score', None)


def solution_records(root, family, published, suites, submissions, errors):
    # Never recurse through solution trees. Only named scores directly in versioned cells.
    for protocol in dirs(family / 'solutions'):
        if not VERSION.fullmatch(protocol.name):
            continue
        for layer in [protocol, *(d for d in dirs(protocol) if VERSION.fullmatch(d.name))]:
            for cell in dirs(layer):
                match = CELL.fullmatch(cell.name)
                if not match or not MODEL.fullmatch(match[1]) or not symbol(match[1]):
                    continue
                model, setting, attempt = match[1], match[2], int(match[3])
                store = {'v6.3': 'store-v63', 'v6.2': 'store-v62'}.get(protocol.name, 'store')
                version = layer.name if layer != protocol else None
                for path in files(cell):
                    if not re.fullmatch(r'score(?:[.-][a-zA-Z0-9_.-]+)?\.json', path.name) or not symbol(path.name):
                        continue
                    src = load(path, errors)
                    data = clean(src)
                    task = data.get('task') or family.name + ('-' + version if version else '')
                    row = context(store, task, 'solution_score', protocol=protocol.name, model=model,
                                  setting=setting, attempt=attempt, file=str(path.relative_to(root)),
                                  current=path.name == 'score.json', family=family.name)
                    key = family.name, protocol.name, version, model, setting, attempt
                    board = published.get(key)
                    if board:
                        row.update(select(board, 'submission dev_run task version'))
                    score_link(row, data, suites, submissions)
                    row['version'] = row.get('version') or task_version(row['task'])
                    if family.name == 'ihvp-sequence':
                        direct = re.fullmatch(r'scripts/analyze/ihvp-v4-runs.py final \((final-[a-zA-Z0-9_.-]+-private)\)',
                                              src.get('source') or '')
                        if direct:
                            row['direct_id'] = 'ihvp-v4/' + direct[1]
                    yield row


def calibration_records(root, family, errors):
    analysis = family / 'analysis'
    for path in files(analysis):
        if not re.fullmatch(r'CALIBRATION-v[0-9.]+\.json', path.name):
            continue
        doc = clean(load(path, errors))
        if doc.get('task'):
            yield context('store-dual-ten', doc['task'], 'calibration', split='both',
                          file=str(path.relative_to(root)), evidence=doc, baseline=doc.get('baseline'),
                          method=doc.get('algorithm'))
    for folder in dirs(analysis):
        if not re.fullmatch(r'(?:pilot|minimax-m4|hy4)-v\d+(?:\.\d+)?', folder.name):
            continue
        path = folder / 'record.json'
        doc = load(path, errors)
        if not doc.get('task'):
            continue
        data = clean(select(doc, """
            task model protocol setting submission dev_run job score program P B V T G stop decision
            reviewers_agree families feedback seal_sha256 source_sha256 time_limit_s development_seconds
            self_assessment
        """))
        row = context('store-dual-ten', data['task'], 'dual_result', file=str(path.relative_to(root)),
                      evidence=data, job_id=data.get('job'), measurement=verdict(data))
        row.update(select(data, 'model submission dev_run protocol setting score'))
        extract_score(row, as_dict(data.get('program')))
        row['score'] = data.get('score')
        yield row
    if family.name == 'exponential':
        for version in ('r2', 'r3', 'r4'):
            path = family / 'references' / version / 'private-measurement.json'
            data = clean(load(path, errors))
            if data:
                yield context('store-v63', 'exponential-v3', 'calibration', method='panel-' + version,
                              evidence=data, file=str(path.relative_to(root)))
        for version in ('r3', 'r4'):
            public = family / 'references' / version / 'public-members.json'
            if version == 'r3' and public.with_name('public-members.r3.json').is_file():
                public = public.with_name('public-members.r3.json')
            if data := clean(load(public, errors)):
                yield context('store-public-exp2', 'exponential-v3', 'calibration', method='panel-' + version,
                              split='public', evidence=data, file=str(public.relative_to(root)))


def curve_records(root, suites, subs, errors):
    base = root / 'var/raw/scale-curves'
    scores = load(base / 'scores.json', errors)
    queued = load(base / 'queued.json', errors)
    registry = load(base / 'registry.json', errors)
    for key in sorted(registry.keys() | scores.keys()):
        match = re.fullmatch(fr'({RUN.pattern})/test-(\d+)', key)
        if not match:
            continue
        data = clean(scores.get(key, {}))
        sub = registry.get(key) or data.get('submission')
        if not SUBMISSION.fullmatch(sub or ''):
            continue
        queue = as_dict(queued.get(sub))
        row = context('store-curves', sub.rsplit('-', 2)[0], 'curve_score', submission=sub,
                      dev_run=match[1], test=int(match[2]), job_id=symbol(queue.get('job')),
                      superseded=symbol(queue.get('superseded')), suite=symbol(queue.get('suite')))
        original = f'ihvp-v4/{sub}-private'
        if queue.get('direct') == original:
            row['direct_id'] = queue['direct']
        elif (queue.get('superseded_direct') == original
              and re.fullmatch(fr'ihvp-v4/{re.escape(sub)}-retry-\d{{8}}-private', queue.get('direct') or '')):
            row['direct_id'] = queue['direct']
            row['superseded_direct'] = original
        row.update(select(subs.get(sub, {}), 'model protocol setting public_score t_s'))
        score_link(row, data, suites, subs)
        yield row
    for path in files(base / 'suite-scores'):
        if path.suffix == '.json' and SUITE.fullmatch(path.stem):
            row = context('store-curves', path.stem[6:].rsplit('-', 2)[0], 'curve_suite_score', suite=path.stem)
            score_link(row, clean(load(path, errors)), suites, subs)
            yield row


def external_scores(root, names, suites, subs, archive):
    """Structured score publications are separate evidence, not replacements for run-time scores."""
    direct = {}
    for family in dirs(root / 'tasks'):
        if not TASK.fullmatch(family.name):
            continue
        published = {}
        for row in board_records(family, names, archive.errors):
            row.update(select(subs.get(row.get('submission'), {}), 'dev_run'))
            key = (family.name, row.get('protocol'), row.get('version'), row['model'],
                   row.get('setting'), row.get('attempt', 1))
            published[key] = row
            archive.write(row)
        for row in solution_records(root, family, published, suites, subs, archive.errors):
            archive.write(row)
            if row.get('direct_id') and row['current']:
                direct[row['direct_id']] = row
        for row in calibration_records(root, family, archive.errors):
            archive.write(row)
    for row in curve_records(root, suites, subs, archive.errors):
        archive.write(row)
        if row.get('direct_id'):
            direct[row['direct_id']] = row
    return direct


def progress(stage, **counts):
    print(json.dumps({'stage': stage, **counts}, sort_keys=True), flush=True)


def repeats_record(item):
    grade, ref = item
    errors = Counter()
    runs = conic_runs(grade, errors)
    return dict(type='conic_repeats', **ref, runs=runs, repeat_rows=len(runs)), errors


def fresh_archive(out, budget, since):
    if not safe_parent(out) or (out / 'manifest.json').exists():
        raise ValueError('occupied destination')
    # An interrupted, unpublished export can be restarted. Never touch a committed snapshot.
    for member in files(out):
        if re.fullmatch(r'evidence-\d{4}\.jsonl\.gz(?:\.partial)?|(?:index|coverage)\.csv|manifest\.partial', member.name):
            member.unlink()
    return Archive(out, budget, since)


def export(root, out, since=None, budget=MAX_BYTES, verbose=False, refresh_exponential=False):
    safe_parent.cache_clear()
    paths = stores(root)
    if not paths:
        raise ValueError('missing stores')
    priority = ['store-v63', 'store-dual-ten', 'store-public-v63', 'store-curves', 'store-public-conic',
                'store-public-exp2', 'store']
    paths.sort(key=lambda p: priority.index(p.name) if p.name in priority else len(priority))
    names = [p.name for p in paths]
    cutoff = datetime.fromisoformat(since).timestamp() if since else None
    archive = fresh_archive(out, budget, since)
    subs, suites, shards = {}, {}, defaultdict(dict)
    by_run, per_store, repeats = {}, {}, []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for store in paths:
            local = per_store[store.name] = {}
            # Inspect only the summaries, including old runs when refreshing the curve catalogue.
            for _, _, path in direct_items(store, None):
                summary = load(path / 'summary.json', archive.errors)
                if verdict(clean(select(summary, 'status exit_status'))) == 'unmeasured':
                    archive.unmeasured_direct.add((store.name, str(path.relative_to(store))))
            folders = (p for p in dirs(store / 'submissions') if SUBMISSION.fullmatch(p.name))
            for row, errors in bounded_map(pool, submission_record, folders):
                archive.errors.update(errors)
                local[row['submission']] = row
                subs.setdefault(row['submission'], row)
                if row.get('dev_run') and not row.get('test'):
                    by_run[row['dev_run']] = row
                archive.write(row)
            for row in suite_records(store, local, archive.errors):
                archive.write(row)
                suites.setdefault(row['suite'], row)
                plan = row.get('plan') or row.get('report') or {}
                for i, shard in enumerate(plan.get('shards') or [], 1):
                    if JOB.fullmatch(shard.get('job') or ''):
                        shards[store.name][shard['job']] = {
                            **select(row, 'suite task submission reference'), 'shard_index': i,
                            'shard_count': len(plan['shards']), 'planned_cases': shard.get('cases')}
            for row in baseline_records(store, archive.errors):
                archive.write(row)
        for store in paths:
            feedback = ((path, by_run.get(run.name, {})) for run in dirs(store / 'dev-runs')
                        if RUN.fullmatch(run.name) for path in dirs(run / 'evaluations')
                        if re.fullmatch(r'test-\d+', path.name))
            for row, errors in bounded_map(pool, feedback_record, feedback):
                archive.errors.update(errors)
                archive.write(row)
        direct = external_scores(root, names, suites, subs, archive)
        archive.close_volume()
        if verbose:
            progress('indices', counts=archive.counts, errors=archive.errors)
        for store in paths:
            local = per_store[store.name]
            for row, errors in bounded_map(pool, direct_record, direct_items(store, cutoff)):
                archive.errors.update(errors)
                row.update(select(direct.get(row['direct_id'], {}),
                                  'submission dev_run model setting attempt test score weak strong'))
                row.update(select(local.get(row.get('submission'), {}), 'dev_run test model setting protocol'))
                archive.write(row)
            jobs = job_items(store, local, shards[store.name], cutoff, archive.errors, refresh_exponential)
            for row, errors in bounded_map(pool, job_record, jobs):
                archive.errors.update(errors)
                if row['task'].startswith('conic'):
                    base = 'superseded' if row['state'] == 'superseded' else 'results'
                    grade = store / base / row.get('attempt_id', row['job_id']) / 'grade'
                    keys = 'store task split version job_id state attempt_id suite submission dev_run test'
                    repeats.append((grade, select(row, keys)))
                if row['state'] == 'done' and row.get('kind') == 'shard':
                    archive.stats['done_shards'] += 1
                if row['task'].startswith('trajectory-covariance'):
                    archive.stats['trajectory_cases'] += row['case_rows']
                    archive.stats['trajectory_losses'] += sum(
                        finite(c.get('loss')) for part in row['parts'].values() for c in part['cases'])
                if row.get('score') is not None:
                    archive.stats['scored_jobs'] += 1
                archive.write(row)
            if verbose and store.name in priority:
                progress('jobs', stores_completed=names.index(store.name) + 1, jobs=archive.counts['job'],
                         cases=archive.stats['case_rows'], errors=archive.errors)
        archive.close_volume()
        for row, errors in bounded_map(pool, repeats_record, repeats):
            archive.errors.update(errors)
            if row['runs']:
                archive.write(row)
                archive.stats['conic_repeat_files'] += row['repeat_rows']
                if verbose and archive.counts['conic_repeats'] % 300 == 0:
                    progress('repeats', records=archive.stats['conic_repeat_files'])
    return archive.finish(names)


def disk_used(folder):
    return sum(f.stat().st_size for f in files(folder)) + sum(disk_used(p) for p in dirs(folder))


def exponential_checks(root, job, errors):
    """Supplement session times with the verifier's scalar accuracy checks, never vectors."""
    store, jid = job['store'], job['job_id']
    attempt = job.get('attempt_id', jid)
    if not symbol(store) or not store.startswith('store') or not JOB.fullmatch(jid):
        raise ValueError('invalid job locator')
    if not re.fullmatch(fr'{jid}(?:\.abandoned-\d+)?', attempt):
        raise ValueError('invalid attempt locator')
    group = 'superseded' if job['state'] == 'superseded' else 'results'
    grade = root / 'var/stores' / store / group / attempt / 'grade'
    stats, parts = Counter(), {}
    for method, part in job['parts'].items():
        if not symbol(method) or not part.get('runs'):
            continue
        folder = grade if method in ('candidate', 'paired_reference') else grade / 'panel' / method
        result = load(folder / 'evaluation.json', errors)
        runs = result.get('paired_runs' if method == 'paired_reference' else 'runs') or []
        if len(runs) != len(part['runs']):
            errors['changed_evaluation'] += 1
            continue
        checks = []
        for saved, run in zip(part['runs'], runs):
            if clean(select(run, 'id repeat time_seconds valid')) != select(saved, 'id repeat time_seconds valid'):
                errors['changed_run'] += 1
                continue
            row = select(saved, 'id repeat')
            row['errors'] = []
            for test in run.get('errors') or []:
                if not isinstance(test, dict):
                    continue
                check = clean(select(test, 'passed error_inf scaled_error'))
                if check.get('passed') is False:
                    check.update(clean(select(test, 'reason')))
                a, b = check.get('error_inf'), check.get('scaled_error')
                if finite(a) and finite(b) and a > 0 and b > 0 and math.isfinite(a / b):
                    check['inferred_threshold'] = a / b
                    stats['thresholds'] += 1
                row['errors'].append(check)
                stats['checks'] += 1
                stats['passing_checks'] += int(check.get('passed') is True)
            checks.append(row)
        parts[method] = checks
    if parts:
        later = job['task'] in ('exponential-v3', 'exponential-v3.1', 'exponential-dual-v2')
        # Protocol limits in the v1/v2 scorer and scripts/seal/prepare_exp_v3.py.
        limits = dict(one_shot_s=15 if later else 60, reuse_s=150 if later else 240,
                      startup_s=10 if later else 15, memory_bytes=4 << 30, scaled_error_max=1)
        return dict(type='exponential_checks', parts=parts, protocol_limits=limits, **stats,
                    **select(job, 'store task version split job_id attempt_id submission dev_run suite state test'))
    return None


def compare(counts, name, observed, computed):
    if finite(observed) and finite(computed):
        match = math.isclose(observed, computed, rel_tol=1e-10, abs_tol=1e-14)
        counts[name + ('_matched' if match else '_different')] += 1


def check_means(row, counts):
    """Check independent projections of recorded numbers, never change scores or fill missing cases."""
    for part in row['parts'].values():
        cases = part['cases']
        if not cases:
            continue
        if row['task'].startswith('trajectory-covariance'):
            cells = defaultdict(list)
            for case in cases:
                loss = case.get('loss')
                if loss is None and finite(case.get('d')) and case['d'] > 0:
                    loss = math.sqrt(case['d'])
                if not finite(loss) or not case.get('model') or not case.get('length'):
                    break
                cells[case['model'], case['length']].append(loss)
            else:
                error = sum(sum(values) / len(values) for values in cells.values()) / len(cells)
                compare(counts, 'trajectory_means', part['metrics'].get('raw_error'), error)
        elif row['task'].startswith('ihvp-sequence'):
            valid = [c['energy_loss'] for c in cases if c.get('status') == 'ok' and finite(c.get('energy_loss'))]
            if len(valid) == len(cases):
                compare(counts, 'ihvp_means', part['summary'].get('raw_error'), sum(valid) / len(valid))
            for sequence in part['sequences']:
                steps = sequence['steps_data']
                if steps and all(finite(s.get('hvp_vectors')) for s in steps):
                    compare(counts, 'hvp_totals', sequence.get('hvp_calls'), sum(s['hvp_vectors'] for s in steps))
        elif row['task'].startswith('conic') and all(isinstance(c.get('success'), bool) for c in cases):
            compare(counts, 'conic_rates', row['metrics'].get('success_rate'),
                    sum(c['success'] for c in cases) / len(cases))


def audit(row, counts):
    kind = row['type']
    if kind in ('job', 'feedback', 'submission', 'solution_score', 'direct'):
        if row.get('measurement') == 'unmeasured' and finite(row.get('score')):
            raise ValueError('score on unmeasured evidence')
        counts[f"{kind}_{row.get('measurement', 'unknown')}"] += 1
        if row.get('dev_run'):
            counts[f'{kind}_linked_dev'] += 1
        if finite(row.get('score')):
            counts[f'{kind}_scored'] += 1
    if kind in ('direct', 'job'):
        check_means(row, counts)
        counts[kind + '_cases'] += row['case_rows']
        counts[kind + '_sequences'] += row['sequence_details']
        counts[kind + '_steps'] += row['step_rows']
        for part in row['parts'].values():
            counts['missing_case_id'] += sum(
                not any(c.get(k) is not None for k in ('id', 'case_id', 'case', 'scene', 'sequence'))
                for c in part['cases'])
        if row['task'].startswith('conic'):
            counts['conic_observed_repeats'] += row['repeat_rows']
        if row['task'].startswith('trajectory-covariance'):
            counts['trajectory_with_parent'] += sum('parent' in c for p in row['parts'].values() for c in p['cases'])
    if kind == 'solution_score' and row['current']:
        counts['current_scores'] += 1
    if kind == 'feedback' and row.get('report'):
        counts['feedback_reports'] += 1
    if kind == 'dual_result':
        data = row['evidence']
        if all(finite(data.get(k)) for k in ('P', 'T', 'G')) and data['P'] * data['T'] >= 0:
            compare(counts, 'dual_totals', row.get('score'), data['G'] * min(100, math.sqrt(data['P'] * data['T'])))


def checks(root, out, budget):
    """Independent second pass: do not rewrite the main snapshot or duplicate its measurements."""
    dest = out / 'checks'
    archive = fresh_archive(dest, budget, None)
    tasks, superseded = set(), set()
    reports, public_jobs, curve_jobs = set(), set(), set()

    def inspect(row):
        audit(row, archive.stats)
        if row.get('dev_run') and row.get('test'):
            key = row['dev_run'], row['test']
            if row['type'] == 'feedback' and row.get('report'):
                reports.add(key)
            elif row['type'] == 'job' and row['split'] == 'public':
                public_jobs.add(key)
            elif row['type'] == 'curve_score':
                curve_jobs.add(key)
        if row['type'] != 'job':
            return
        tasks.add(row['task'])
        if row['state'] == 'superseded':
            superseded.add((row['store'], row['job_id']))
        if row['task'].startswith('exponential'):
            extra = exponential_checks(root, row, archive.errors)
            if extra:
                archive.write(extra)
                for field in ('checks', 'passing_checks', 'thresholds'):
                    archive.stats['exponential_' + field] += extra.get(field, 0)

    previous = verify(out, inspect)
    archive.since = previous['since_utc']
    archive.stats['job_tasks'] = len(tasks)
    archive.stats['feedback_with_public_job'] = len(reports & public_jobs)
    archive.stats['feedback_with_private_curve'] = len(reports & curve_jobs)
    for store in stores(root):
        if store.name != 'store-v63':
            continue
        for label in ('r2-tuning', 'r2-tuning/v2', 'r3-tuning', 'r3-tuning/rev3'):
            path = store / 'ihvp-v4' / label / 'selection.json'
            if doc := load(path, archive.errors):
                data = clean(select(doc, 'budgets candidates winner r1 cg trials eligible_for_private'))
                archive.write(context(store.name, 'ihvp-sequence-v4', 'selection', split='public',
                                      method=label, evidence=data))
        for ordinal, path in enumerate(dirs(store / 'superseded'), 1):
            if not symbol(path.name):
                continue
            result = clean(load(path / 'result.json', archive.errors))
            doc = clean(load(path / 'score.json', archive.errors))
            jid = next((k for k in (result.get('job'), doc.get('id'), path.name) if JOB.fullmatch(k or '')), None)
            if not (result or doc) or (store.name, jid) in superseded:
                continue
            row = context(store.name, result.get('task') or doc.get('task') or 'unknown', 'superseded_score',
                          state='superseded', job_id=jid, ordinal=ordinal, result=result, scoring=doc,
                          measurement=verdict(doc), **select(doc | result, 'submission source_sha256'))
            extract_score(row, doc)
            archive.write(row)
    archive.finish(previous['stores'])
    return verify(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--since', help='UTC date/time: add a delta directory with new or changed jobs')
    mode.add_argument('--verify', action='store_true', help='verify the base export and all deltas only')
    mode.add_argument('--checks-only', action='store_true', help='complete the second pass on an existing base export')
    parser.add_argument('--test-first', action='store_true', help='check local fixtures on this same lease')
    parser.add_argument('--refresh-exponential', action='store_true',
                        help='Also rebuild all exponential suite shards in a delta (corrected matrix labels)')
    args = parser.parse_args()
    if not os.environ.get('LEASE_CPUSET'):
        raise RuntimeError('dev lease required')
    os.umask(0o077)
    if args.test_first:
        import unittest
        tests = unittest.defaultTestLoader.loadTestsFromName('scripts.paper.test_evaluations')
        result = unittest.TextTestRunner(stream=io.StringIO()).run(tests)
        progress('tests', tests=result.testsRun, failed=len(result.failures), errors=len(result.errors))
        if not result.wasSuccessful():
            return 1
    if args.verify:
        for path in [OUT, *[p for p in dirs(OUT) if p.name.startswith('delta-')]]:
            for directory in (path, path / 'checks'):
                manifest = verify(directory)
                progress('verified', volumes=len(manifest['volumes']), counts=manifest['counts'])
        return 0
    destination, since = OUT, None
    if args.since:
        dt = datetime.fromisoformat(args.since)
        since = dt.replace(tzinfo=dt.tzinfo or timezone.utc).astimezone(timezone.utc).isoformat()
        destination = OUT / datetime.now(timezone.utc).strftime('delta-%Y%m%dT%H%M%SZ')
    if not args.checks_only:
        export(ROOT, destination, since=since, budget=MAX_BYTES - disk_used(OUT), verbose=True,
               refresh_exponential=args.refresh_exponential)
    details = checks(ROOT, destination, MAX_BYTES - disk_used(OUT))
    manifest = json.loads((destination / 'manifest.json').read_bytes())
    progress('checks', volumes=len(details['volumes']), stats=details['stats'],
             counts=details['counts'], errors=details['errors'])
    progress('verified', stores=len(manifest['stores']), volumes=len(manifest['volumes']),
             size_bytes=disk_used(OUT), counts=manifest['counts'], stats=manifest['stats'],
             states=manifest['queue_states'], errors=manifest['errors'])
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        # No exception text, filenames, input values or stack dumps in terminal output.
        import traceback
        progress('stopped', error=type(exc).__name__, line=traceback.extract_tb(exc.__traceback__)[-1].lineno)
        sys.exit(1)
