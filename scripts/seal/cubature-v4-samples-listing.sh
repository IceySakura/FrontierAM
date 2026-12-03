#!/usr/bin/env bash
# Rebuild tasks/blackbox-cubature/versions/v4/workspace/samples/samples.json for a new strong reference: e_reference of
# every served sample is recomputed with the reference's per-dimension CONFIG (estimate(f, d, 2048, seed, CONFIG[d])
# against the oracle's exact integral, clipped to [-15, 0]); ids, seeds, exact integrals, e_mc and the note stay as they
# are. Runs in the task image on one grade lease. Reseal afterwards (scripts/seal/prepare_cubature_v4.py --force).
# Usage: cubature-v4-samples-listing.sh REFERENCE_SOURCE_DIR [OUTPUT]   (default OUTPUT: the workspace listing itself)
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=$(realpath "$1")
V4=$PWD/tasks/blackbox-cubature/versions/v4
DEST=$(realpath -m "${2:-$V4/workspace/samples/samples.json}")
OUT=$(mktemp -d)
cat > "$OUT/listing.py" <<'PY'
import importlib.util, json, math, sys
sys.path.insert(0, '/work/source')
import reference
spec = importlib.util.spec_from_file_location('oracle', '/work/oracle.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)
served = {c['case_id']: c for c in json.load(open('/work/samples.json'))['cases']}
listing = json.load(open('/work/listing.json'))
for item in listing['instances']:
    case = served[item['id']]
    d, exact = case['dimension'], oracle.exact(case)
    value = reference.estimate(lambda x, c=case: oracle.values(c, x), d, 2048, int(case['seed']), reference.CONFIG[str(d)])
    e = math.log10(max(abs(value - exact) / abs(exact), 1e-300)) if math.isfinite(value) else 0.0
    item['e_reference'] = min(0.0, max(-15.0, e))
json.dump(listing, open('/out/samples.json', 'w'), indent=1)
print(json.dumps({i['id']: round(i['e_reference'], 3) for i in listing['instances']}))
PY
PYTHONPATH=$PWD nexus/.venv/bin/python scripts/ops/with_lease.py --kind grade --memory-gib 3 \
    --label "cubature v4 samples listing" --timeout 7200 -- \
    env SRC="$SRC" V4="$V4" OUT="$OUT" bash -c 'docker run --rm --network none --cpus 1 --cpuset-cpus "$LEASE_CPUSET" \
        -v "$SRC:/work/source:ro" -v "$V4/data/private/grader/oracle.py:/work/oracle.py:ro" \
        -v "$V4/data/private/samples.json:/work/samples.json:ro" -v "$V4/workspace/samples/samples.json:/work/listing.json:ro" \
        -v "$OUT:/out" -v "$OUT/listing.py:/work/listing.py:ro" frontieram-blackbox-cubature:amd64-v5-r1 python3 /work/listing.py'
cp "$OUT/samples.json" "$DEST"
rm -rf "$OUT"
