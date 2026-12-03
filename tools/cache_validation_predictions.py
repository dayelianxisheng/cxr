"""Cache fixed best-checkpoint validation probabilities for ensemble development."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

p=argparse.ArgumentParser()
for k in ('solution','checkpoint','manifest','output'): p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=8)
p.add_argument('--batch-size',type=int,default=2)
p.add_argument('--hflip-tta',action='store_true')
a=p.parse_args();torch.set_num_threads(a.threads)
sys.path.insert(0,str(a.solution.resolve()))
from lib.config import ModelConfig
from lib.dataset import StudyDataset,collate_studies
from lib.modeling import StudyClassifier
from lib.transforms import make_transforms
from lib.metrics import multilabel_metrics
s=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
cfg=ModelConfig(**s['config']);model=StudyClassifier(cfg,pretrained=False)
model.load_state_dict(s['model_state_dict'],strict=True);model.to(a.device).eval()
settings={}
r=a.checkpoint.parent/'run_config.json'
if r.exists():
 d=json.loads(r.read_text()); settings=d.get('args',d.get('training',d))
extra={}
for k in ('robust_view_labels','ap_multi_near_duplicate_suppression','near_duplicate_hamming_threshold','near_duplicate_correlation_threshold'):
 if k in settings: extra[k]=settings[k]
ds=StudyDataset(a.manifest,Path('/'),make_transforms(cfg.image_size,train=False,normalization=cfg.normalization,resize_mode=cfg.resize_mode),num_classes=cfg.num_classes,max_images=cfg.max_images,train=False,labeled=True,**extra)
assert len(ds)==1559, len(ds)
loader=DataLoader(ds,batch_size=a.batch_size,num_workers=2,collate_fn=collate_studies)
ids=[];ys=[];ps=[];start=time.monotonic()
print(json.dumps({'checkpoint':str(a.checkpoint),'epoch':s.get('epoch'),'original_primary':s.get('official_primary'),'studies':len(ds),'device':a.device,'extra':extra,'hflip_tta':a.hflip_tta}),flush=True)
with torch.inference_mode(),torch.autocast(a.device,dtype=torch.bfloat16 if a.device=='cpu' else torch.float16):
 for i,b in enumerate(loader,1):
  images,views,mask=(b[k].to(a.device) for k in ('images','view_ids','view_mask'))
  out=model(images,views,mask)
  if isinstance(out,dict):out=out['logits']
  probability=out.float().sigmoid()
  if a.hflip_tta:
   flipped=model(torch.flip(images,dims=(-1,)),views,mask)
   if isinstance(flipped,dict):flipped=flipped['logits']
   probability=(probability+flipped.float().sigmoid())*.5
  ids.extend(b['study_ids']);ys.append(b['targets'].numpy());ps.append(probability.cpu().numpy())
  if i==1 or i%100==0 or i==len(loader):print(f'step={i}/{len(loader)} elapsed={time.monotonic()-start:.1f}s',flush=True)
y=np.concatenate(ys);pred=np.concatenate(ps)
assert np.isfinite(pred).all()
a.output.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(a.output,study_ids=ids,labels=y,probabilities=pred)
metrics=multilabel_metrics(y,pred)
metadata=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),epoch=s.get('epoch'),selection_primary=s.get('official_primary'),hflip_tta=a.hflip_tta,precision='bf16' if a.device=='cpu' else 'fp16',elapsed_seconds=time.monotonic()-start,metrics=metrics)
a.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata),flush=True)
