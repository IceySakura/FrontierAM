"""Run the author's per-case grader on a v3 batch, without the v1 schedule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from arena.operator_drivers.fluorescence import public_grade  # noqa: E402


class BatchRuntime:
    """Keep the original build, sandbox, validation, float64 nMSE and failure rules."""

    def __init__(self, runtime, split):
        self.runtime = runtime
        self.split = split
        self.scope = {'samples': 'samples', 'feedback': 'public', 'scored': 'private'}[split]

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def aggregate(self, rows, **options):
        # Cap each term, not the batch mean. Retain uncapped diagnostics.
        for row in rows:
            if row['status'] == 'ok':
                row['nmse_uncapped'] = row['nmse']
                row['nmse'] = min(row['nmse'], 1.0)
        summary = self.runtime.aggregate(rows, **options)
        if summary['status'] == 'ok':
            summary['mean_nmse_uncapped'] = sum(r['nmse_uncapped'] for r in rows) / len(rows)
        return summary

    def write(self, path, data):
        # public_grade sets 'public' unconditionally. Replace it *before* the
        # first write, including for build errors and incomplete executions.
        if path.name == 'summary.json':
            data.update(scope=self.scope, data=self.split)
        self.runtime.write(path, data)


def main():
    runtime, dataset, source, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime))
    import grade

    if grade.CASE_LIMIT_S != 1.25:
        raise RuntimeError('wrong fluorescence case budget')
    public_grade(BatchRuntime(grade, dataset.resolve().name), source, dataset, out)


if __name__ == '__main__':
    main()
