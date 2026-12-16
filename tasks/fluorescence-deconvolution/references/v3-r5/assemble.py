"""Assemble a standalone candidate; do not modify either human source tree."""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / 'var/raw/fluor-v3-r5'
FAST = HERE.parent / 'v3-r4-fast'
ORIGINAL = ROOT / 'var/raw/fluorescence-v3-fast/source'
PUBLIC = ROOT / 'var/raw/experiment-variants/fluorescence-deconvolution-v3-final'
DEFAULT = dict(noise='original', mix=1.0, shot=1.0, read=1.0, old_cond=False,
               scale=1.0, bank=8, shifts=1.0, ridge=1.0, relax=1.0, views=[0, 1], post={})


def check_lease():
    if not os.environ.get('LEASE_CPUSET') or len(os.sched_getaffinity(0)) != 1:
        raise SystemExit('Use with_lease.py --kind dev --pin, as documented in README.md')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        if os.environ.get(key) != '1':
            raise SystemExit(f'Require {key}=1')
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise SystemExit('Use nice -n 19')
    WORK.mkdir(parents=True, exist_ok=True)


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def digest(path):
    """Hash every source file, its basename and executable bit; exclude local .so."""
    h = hashlib.sha256()
    for f in sorted(path.iterdir()):
        assert not f.is_symlink() and f.is_file() and f.stat().st_nlink == 1, f
        if f.name != 'direct.so':
            h.update(f.name.encode() + b'\0' + bytes([bool(f.stat().st_mode & 0o111)]))
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def compile_source(path):
    subprocess.run(['./build.sh'], cwd=path, check=True, timeout=300)


def control(build=False):
    # Repack directly from the human .npz, *redirecting* the r4-fast assembler's
    # output before calling it. No hardlinks or edits to the live inference dir.
    check_lease()
    fast = module(FAST / 'assemble.py')
    fast.WORK = WORK / 'r4-fast'
    path = fast.assemble(backend='direct')
    if ORIGINAL.exists() and digest(ORIGINAL) != digest(path):
        raise RuntimeError('r4-fast bytes differ from the live reference')
    if build:
        compile_source(path)
    return path


def render(source, settings):
    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'r4-fast graph changed at {old!r}')
        source = source.replace(old, new)

    change('unchanged r4 reconstruction', 'r5 public variant')
    change('# Frozen selected r4 configuration (SELECTION.md Rule v2)',
           f'CFG = {settings!r}\n\n' + (HERE / 'adapt.py').read_text().split('\n', 2)[2])
    change('TTA_SYMS = (0, 1)', 'TTA_SYMS = tuple(CFG["views"])')
    change('CG_ITERS = 8', 'CG_ITERS = CFG["bank"]')
    change('scale = float(max(np.sqrt', 'scale = CFG["scale"] * float(max(np.sqrt')
    change('alpha_raw, sigma_raw = estimate_pg_decensored(obs64)',
           'original = estimate_pg_decensored(obs64)\n'
           '    alpha_raw, sigma_raw = adapt_noise(obs64, original, CFG, _Phi)\n'
           '    ac, sc = original if CFG["old_cond"] else (alpha_raw, sigma_raw)')
    change('psf_noise_descriptor(y, psf64, alpha, sigma)',
           'psf_noise_descriptor(y, psf64, ac / scale, sc / scale)')
    change("'scale': scale,", "'scale': scale,\n        'sensor': project_noise(*original),")
    change('lambdas=LAMBDAS, iters=cg_iters',
           'lambdas=[l * CFG["shifts"] for l in LAMBDAS], iters=cg_iters')
    change('float(lams[k - 1]), cg_iters', 'float(lams[k - 1]) * CFG["ridge"], cg_iters')
    change('z = np.maximum(x_dc + delta, 0.0)',
           'z = relax(z, np.maximum(x_dc + delta, 0.0), CFG["relax"])')
    if settings['post']:
        change('    if any(p[1] > 0 for p in pad_spec):',
               '    pred = postprocess(pred, obs_in, fe, CFG["post"], _Phi, inv_mills_neg, _smooth3_binomial)\n'
               '    if any(p[1] > 0 for p in pad_spec):')
    return source


def candidate(base, cfg, dest, build=False):
    assert dest.is_relative_to(WORK)
    settings = json.loads(json.dumps(DEFAULT | cfg, sort_keys=True, allow_nan=False))
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ('build.sh', 'direct.c', 'modl_usr_2s_m.npy', 'modl_usr_2s_m.json'):
        shutil.copy(base / filename, dest / filename)
    (dest / 'solution.py').write_text(render((base / 'solution.py').read_text(), settings))
    upstream = (base / 'README.md').read_text()
    (dest / 'README.md').write_text(
        '# Fluorescence v3 — r5\n\n'
        'Run `./build.sh` once with GCC, then `python3 -I -B solution.py INPUT.npz OUTPUT.npy` '
        'with NumPy. Human r4-fast weights and CPU kernels, no training or external data at '
        'inference. This package uses the following fixed override of the upstream graph:\n\n'
        f'```json\n{json.dumps(settings, indent=2)}\n```\n\n'
        '`shot` and `read` are multipliers on the unfolded prior’s working noise parameters; '
        '`scale` multiplies RMS(y) in its normalization. `bank` is the front-end CG count; '
        '`views` are joint transforms (bit 0/1/2: flip Z/Y/X, bit 3: then swap Y and X). '
        'These settings are global, with no training or tuning at inference.\n\n'
        'In the post-prior correction `sensor` selects the physical projection of the '
        'unmodified noise estimates. With mu=Ax and v=a*mu+s², `weighted` uses '
        'W=mean(v)/v; `mobile` uses D=clip((x/mean(x))^exponent,0.05,cap) '
        '(defaults 1 and 20). A `steps` value of 0 denotes one explicit projected '
        'backprojection [x+amount*D*Aᵀ(W*r)/max(Aᵀ1,0.05)]₊; positive counts are '
        'CG steps. The residual r=y-mu substitutes the conditional residual at clipped '
        'zeros. See Landweber (1951), Bonettini et al. (Inverse Problems 2009), and '
        'the method references below. No outside data or services at inference.\n\n'
        '## Upstream r4-fast (before these overrides)\n\n' + upstream)
    if build:
        compile_source(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    base = control()
    frozen = json.loads((HERE / 'frozen.json').read_text())
    dest = candidate(base, frozen['config'], WORK / 'source')
    if digest(dest) != frozen['sha256']:
        raise RuntimeError('Package changed since freeze')
    if args.build:
        compile_source(dest)
    print(dest)


if __name__ == '__main__':
    main()
