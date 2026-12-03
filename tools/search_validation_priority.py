"""Run the high-validation-score subset as soon as its prediction caches finish."""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--inventory',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--threshold',type=float,default=.605)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
rows=[r for r in json.loads(a.inventory.read_text()) if r.get('score',0)>a.threshold]
assert len(rows)>=2
subset=a.output/'inventory.json';subset.write_text(json.dumps(rows,indent=2))
print(datetime.datetime.now(),'START',len(rows),'models',len(rows)*(len(rows)-1)//2,'pairs',flush=True)
previous=None
while True:
 missing=[]
 for r in rows:
  path=Path(r['prediction'])
  # These newly evaluated models write metadata only after the NPZ is complete.
  if not path.exists() or not path.with_suffix('.json').exists():
   missing.append(r['name']);continue
  d=np.load(path)
  assert d['probabilities'].shape==(1559,10)
 if missing!=previous:
  print(datetime.datetime.now(),'READY',len(rows)-len(missing),'/',len(rows),'WAIT',missing,flush=True);previous=missing
 if not missing:break
 time.sleep(15)
cmd=[sys.executable,'-u',str(Path(__file__).with_name('search_validation_pairs.py')),'--inventory',str(subset),'--output',str(a.output)]
print('COMMAND',json.dumps(cmd),flush=True)
result=subprocess.run(cmd)
print(datetime.datetime.now(),'EXIT',result.returncode,flush=True)
sys.exit(result.returncode)
