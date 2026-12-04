import datetime
import json
import subprocess
from pathlib import Path

root = Path('/root/autodl-tmp/cxr_latency_benchmark_20261204')
script = root / 'benchmark.py'
python = '/root/miniconda3/bin/python'
failures = []


def run(case, backend, workers, stage, repeats, samples, modes):
    tag = f'{case}_{backend}_w{workers}_{"-".join(modes)}'
    out = root / stage / tag
    out.mkdir(parents=True, exist_ok=True)
    report = out / f'{case}_{backend}.json'
    if report.exists():
        previous = json.loads(report.read_text())
        if len(previous['repeats']) == repeats * len(modes):
            return previous
    command = [
        python, '-u', str(script), '--case', str(case), '--backend', backend,
        '--workers', str(workers), '--samples', str(samples), '--decode', *modes,
        '--repeats', str(repeats), '--output', str(out),
    ]
    print('START', datetime.datetime.now().isoformat(), 'COMMAND', json.dumps(command), flush=True)
    with (out / 'run.log').open('a') as log:
        child = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    print('EXIT', child.returncode, datetime.datetime.now().isoformat(), str(out), flush=True)
    if child.returncode:
        failures.append(dict(case=case, backend=backend, workers=workers, stage=stage, log=str(out / 'run.log')))
        (root / 'failures.json').write_text(json.dumps(failures, indent=2))
        return None
    result = json.loads(report.read_text())
    print('RESULTS', case, backend, workers, [(r['draft'], round(r['avg_cost'], 3)) for r in result['repeats']], flush=True)
    return result


for case in range(1, 5):
    configurations = [('graph', 1), ('eager', 1), ('trt', 1), ('graph', 4), ('trt', 4)]
    if case > 1:
        configurations.append(('trt_streams', 4))
    candidates = []
    for backend, workers in configurations:
        result = run(case, backend, workers, 'screen', 1, 32, ['draft', 'half'])
        if result:
            candidates.extend((r['avg_cost'], backend, workers, r['draft']) for r in result['repeats'])
    # Retest the best TensorRT path and the best CUDA Graph path on the same 100 studies.
    ordered = sorted(candidates)
    picks = []
    if ordered:
        picks += ordered[:2]
    for family in ('graph', 'trt'):
        match = next((c for c in ordered if c[1].startswith(family)), None)
        if match and match not in picks:
            picks.append(match)
    # Full JPEG is the unmodified-input baseline for measuring prediction drift.
    run(case, 'eager', 4, 'baseline', 1, 100, ['full'])
    for _, backend, workers, mode in picks:
        run(case, backend, workers, 'repeat', 3, 100, [mode])

(root / 'COMPLETE.json').write_text(json.dumps(dict(time=datetime.datetime.now().isoformat(), failures=failures), indent=2))
print('COMPLETE', flush=True)
