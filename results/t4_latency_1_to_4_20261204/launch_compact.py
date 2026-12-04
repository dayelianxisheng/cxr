"""Retest compact grayscale transfer after the standard benchmark queue."""
import json
import subprocess
import time
from pathlib import Path

root = Path('/root/autodl-tmp/cxr_latency_benchmark_20261204')
while not (root / 'COMPLETE.json').exists():
    time.sleep(5)

failures = []
for case in range(1, 5):
    candidates = []
    for path in (root / 'repeat').glob(f'{case}_*/{case}_*.json'):
        report = json.loads(path.read_text())
        if len(report['repeats']) == 3:
            mean = sum(x['avg_cost'] for x in report['repeats']) / 3
            candidates.append((mean, report['backend'], report['repeats'][0]['draft']))
    if not candidates:
        continue
    _, backend, decode = min(candidates)
    out = root / 'repeat' / f'{case}_{backend}_w4_{decode}_compact'
    out.mkdir(parents=True, exist_ok=True)
    command = [
        '/root/miniconda3/bin/python', '-u', str(root / 'benchmark_compact.py'),
        '--case', str(case), '--backend', backend, '--workers', '4',
        '--samples', '100', '--decode', decode, '--repeats', '3', '--output', str(out),
    ]
    print(time.ctime(), 'COMMAND', json.dumps(command), flush=True)
    with (out / 'run.log').open('a') as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    print(time.ctime(), 'EXIT', proc.returncode, out, flush=True)
    if proc.returncode:
        failures.append(str(out / 'run.log'))
(root / 'COMPACT_COMPLETE.json').write_text(json.dumps(dict(failures=failures)))
