"""Fixed EMA checkpoint evaluation with the reference 384 letterbox preprocessing."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import StudyDataset
from model import StudyModel
from metrics import final_metrics


def main():
 p=argparse.ArgumentParser()
 for name in ('checkpoint','manifest','image-root','labels','output'):
  p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 rows=list(csv.DictReader(a.manifest.open())); lr=list(csv.DictReader(a.labels.open()))
 labels={r['challenge_study_id']:r for r in lr}
 assert len(labels)==len(lr) and set(labels)=={r['Study_id'] for r in rows}
 for r in rows:
  path=a.image_root/r['image_path'];assert path.is_file(),path
  r['image_path']=str(path);r['Subject_id']=path.parent.parent.name;r['Dicom_id']=path.stem
  l=labels[r['Study_id']]
  y=[int(float(l[f'manual_class_{i}' if l['manual_label_available']=='1' else f'class_{i}'])) for i in range(1,11)]
  assert set(y)<={0,1}
  r['Predict_class']=';'.join(str(i+1) for i,v in enumerate(y) if v)
 manifest=a.output/'manifest.csv'
 with manifest.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 assert state['weights_source']=='ema' and state['size']==384
 model=StudyModel('caformer_s36',weights=None)
 model.load_state_dict(state['model'],strict=True);model.cuda().eval()
 ds=StudyDataset(manifest,train=False,size=384)
 loader=DataLoader(ds,batch_size=4,num_workers=4,pin_memory=True)
 ids=[];ys=[];ps=[];start=time.monotonic()
 print(json.dumps({'epoch':state['epoch'],'validation':state['metrics'],'studies':len(ds),'images':len(rows),'device':'cuda','precision':'fp16','tta':False}),flush=True)
 with torch.inference_mode():
  for step,(images,views,mask,y,sid) in enumerate(loader,1):
   with torch.autocast('cuda',dtype=torch.float16):out=model(images.cuda(),views.cuda(),mask.cuda())
   ps.append(out.float().sigmoid().cpu().numpy());ys.append(y.numpy());ids.extend(sid)
   if step==1 or step%50==0 or step==len(loader):print(f'step={step}/{len(loader)} studies={len(ids)} elapsed={time.monotonic()-start:.1f}s',flush=True)
 prob=np.concatenate(ps);truth=np.concatenate(ys);assert np.isfinite(prob).all()
 result=final_metrics(truth,prob)
 result.update(epoch=state['epoch'],weights_source='ema',studies=len(ids),images=len(rows),size=384,tta=False,precision='cuda_fp16',checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),labels_sha256=hashlib.sha256(a.labels.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),label_policy='manual preferred, otherwise existing mapped labels',elapsed_seconds=time.monotonic()-start)
 np.savez_compressed(a.output/'predictions.npz',study_ids=ids,probabilities=prob,labels=truth)
 (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
