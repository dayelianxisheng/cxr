"""Read-only input gate and training-image transform preview."""
import argparse,csv,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps
from lib.transforms import make_transforms, CropBlackBorder, MultiRepresentation
from lib.dataset import StudyDataset,collate_studies
import yaml
p=argparse.ArgumentParser();p.add_argument('--prior-audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
prior=json.loads(a.prior_audit.read_text());assert prior['passed']
records={}
for filename,digest in prior['inputs'].items():
 path=Path(filename);assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
 rows=list(csv.DictReader(path.open()))
 for row in rows: assert Path(row['image_path']).is_file(),row['image_path']
 records[path.name]=rows
train=records['train_manifest.csv']; valid=records['valid_manifest.csv']
assert not ({r['Subject_id'] for r in train}&{r['Subject_id'] for r in valid})
# Include all view types and source groups, plus deterministic random examples.
selected=[]
for key in sorted({r.get('ViewPosition','') for r in train}):
 selected.extend(next(r for r in train if r.get('ViewPosition','')==key) for _ in range(1))
selected+=random.Random(42).sample(train,12)
selected=selected[:18]
canvas=Image.new('RGB',(1000,200*len(selected)), 'white'); draw=ImageDraw.Draw(canvas)
for i,r in enumerate(selected):
 with Image.open(r['image_path']) as im: image=im.convert('L')
 crop=CropBlackBorder()(image)
 clahe=MultiRepresentation(None,'clahe-pair').representations(image)[1]
 parts=[image,crop,clahe]+MultiRepresentation(None,'global-local').representations(image)[1:3]
 for j,part in enumerate(parts):
  thumb=ImageOps.contain(part,(196,175)).convert('RGB');canvas.paste(thumb,(j*200,i*200+22))
  draw.text((j*200,i*200+2),['original','border crop','CLAHE','tile upper left','tile upper right'][j],fill='black')
canvas.save(a.output/'training_transform_preview.jpg')
checks=[]
for cfgpath in sorted((Path(__file__).parent/'configs').glob('*.yaml')):
 c=yaml.safe_load(cfgpath.read_text());m=c['model'];t=c['training']
 transform=make_transforms(m['image_size'],True,normalization='imagenet',resize_mode=m['resize_mode'],geometry=t['geometry'])
 ds=StudyDataset(Path(next(x for x in prior['inputs'] if x.endswith('/train_manifest.csv'))),Path('/'),transform,max_images=m['max_images'])
 # Largest study exercises expanded representations and preserved study labels.
 idx=max(range(len(ds)),key=lambda k:len(ds.rows[ds.study_ids[k]]))
 batch=collate_studies([ds[idx]])
 assert torch.isfinite(batch['images']).all()
 assert batch['targets'].shape==(1,10)
 assert batch['images'].shape[-2:]==(m['image_size'],m['image_size'])
 if m['resize_mode']=='global-local':assert batch['images'].shape[1]==20
 if m['resize_mode']=='clahe-pair':assert batch['images'].shape[1]==8
 if m['max_images']==999:assert batch['images'].shape[1]==7
 # Evaluation is deterministic and has no randomized image operators.
 ev=make_transforms(m['image_size'],False,normalization='imagenet',resize_mode=m['resize_mode'])
 x,y=ev(image),ev(image)
 if not isinstance(x,list):x,y=[x],[y]
 assert all(torch.equal(u,v) for u,v in zip(x,y))
 checks.append({'name':cfgpath.stem,'largest_sample_shape':list(batch['images'].shape),'passed':True})
report={'passed':True,'inputs':prior['inputs'],'train_images':len(train),'valid_images':len(valid),'checks':checks,'preview':'training_transform_preview.jpg','gpu_smoke':'required at queue launch'}
(a.output/'audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
