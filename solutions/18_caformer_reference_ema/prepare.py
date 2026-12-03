import csv,json
from pathlib import Path
from PIL import Image
from registry import ROOT,OUTPUT
from data import audit_splits
source=Path('/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests')
OUTPUT.mkdir(parents=True,exist_ok=True)
folder=ROOT/'data/384';folder.mkdir(parents=True,exist_ok=True)
for split in ('train','valid'):
 rows=list(csv.DictReader((source/f'{split}_manifest.csv').open()))
 for i,row in enumerate(rows):
  with Image.open(row['image_path']) as im: im.verify()
  row['Predict_class']=';'.join(str(j+1) for j in range(10) if int(float(row[f'class_{j}']))==1)
  if (i+1)%5000==0:print(split,'audited',i+1,flush=True)
 with (folder/f'{split}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 check=ROOT/'checks/data/384';check.mkdir(parents=True,exist_ok=True)
 ids=list(dict.fromkeys(r['Study_id'] for r in rows))[:32]
 with (check/f'{split}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(r for r in rows if r['Study_id'] in ids)
audit=audit_splits(folder/'train.csv',folder/'valid.csv')
assert (audit['train_studies'],audit['valid_studies'])==(26513,1559)
(OUTPUT/'audit.json').write_text(json.dumps(audit,indent=2))
print('AUDIT_PASS',audit,flush=True)
