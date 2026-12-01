#!/usr/bin/env python3
from pathlib import Path
import ast, sys, yaml
root=Path(__file__).resolve().parents[1]
errors=[]
for solution in sorted((root/'solutions').iterdir()):
    if not solution.is_dir(): continue
    required=['README.md','requirements.txt','train.py','run.sh','lib','configs']
    for name in required:
        if not (solution/name).exists(): errors.append(f'{solution.name}: missing {name}')
    for py in solution.rglob('*.py'):
        try: ast.parse(py.read_text(),filename=str(py))
        except Exception as e: errors.append(str(e))
        if 'solutions.common' in py.read_text(): errors.append(f'{py}: cross-solution import')
    for cfg in (solution/'configs').glob('*.yaml'):
        doc=yaml.safe_load(cfg.read_text())
        if not isinstance(doc,dict) or 'model' not in doc or 'training' not in doc: errors.append(f'{cfg}: invalid schema')
if errors:
    print('\n'.join(errors)); raise SystemExit(1)
print(f'OK: {len(list((root/"solutions").iterdir()))} independent solutions validated')
