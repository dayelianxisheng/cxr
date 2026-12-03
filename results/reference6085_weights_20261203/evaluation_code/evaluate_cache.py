import argparse,json,sys,datetime,hashlib
from pathlib import Path
import numpy as np
import torch
from fast_model import FastStudyFusion
p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,'/root/autodl-tmp/cxr_caformer_eval_20261203')
from metrics import final_metrics
torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
print('START',datetime.datetime.now(),str(a.cache),flush=True)
model=FastStudyFusion(torch.device('cuda'));d=np.load(a.cache);ids=d['study_ids'];images=d['images'];views=d['views'];offsets=d['offsets'];truth=d['labels'];assert np.isin(truth,[0,1]).all()
mean=np.array([.485,.456,.406],dtype=np.float32)[:,None,None];std=np.array([.229,.224,.225],dtype=np.float32)[:,None,None]
parts=[[],[]];fused=[];maxdiff=0.
with torch.inference_mode():
 for i,sid in enumerate(ids):
  start,end=offsets[i:i+2]
  x=images[start:end].astype(np.float32)/np.float32(255);x=np.repeat(x[:,None],3,axis=1);x=np.ascontiguousarray((x-mean)/std)
  x=torch.from_numpy(x).cuda();v=torch.from_numpy(views[start:end]).long().cuda()
  focal,ca=model.networks
  with torch.autocast('cuda',dtype=torch.float16):
   f=focal.backbone(x);pooled=(f+focal.view_emb(v)).sum(0,keepdim=True)/x.shape[0];pf=focal.head(pooled).float().sigmoid()
   f=ca.backbone(x);full=ca.norm(f)+ca.view_embedding(v);score=ca.attention(full).float().squeeze(-1);pooled=(full.float()*score.softmax(0).unsqueeze(-1)).sum(0,keepdim=True);pc=ca.head(pooled).float().sigmoid()
  prob=.25*pf+.75*pc
  # Validate actual submission CUDA-graph replay, use graph output for fused score.
  graph,gx,gv,gout=model.graphs[end-start];gx.copy_(x);gv.copy_(v);graph.replay()
  delta=float((prob-gout).abs().max());maxdiff=max(maxdiff,delta)
  assert delta<.005,delta
  parts[0].append(pf.cpu().numpy());parts[1].append(pc.cpu().numpy());fused.append(gout.cpu().numpy())
  if i==0 or (i+1)%200==0:print('STEP',i+1,'/',len(ids),'graph_difference_max',maxdiff,flush=True)
preds=[np.concatenate(p) for p in parts];fusion=np.concatenate(fused)
report=dict(studies=len(ids),precision='T4 CUDA FP16 autocast; FP32 sigmoid/fusion; actual submitted CUDA Graph replay',size=352,max_images=3,weights=[.25,.75],focalnet=final_metrics(truth,preds[0]),caformer_s36=final_metrics(truth,preds[1]),fusion=final_metrics(truth,fusion),direct_vs_graph_max_abs_difference=maxdiff,config=model.config,cache_metadata=json.loads(a.cache.with_suffix('.json').read_text()))
a.output.mkdir(parents=True,exist_ok=True);(a.output/'report.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(a.output/'predictions.npz',study_ids=ids,labels=truth,focalnet=preds[0],caformer=preds[1],probabilities=fusion)
print('COMPLETE',json.dumps(report),flush=True)
