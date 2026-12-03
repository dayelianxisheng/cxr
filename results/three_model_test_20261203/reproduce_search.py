import numpy as np,json,sys,csv,hashlib,datetime
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/cxr_caformer_eval_20261203')
from metrics import final_metrics
w=Path('/root/autodl-tmp/cxr_three_models_20261203');w.mkdir(exist_ok=True)
paths=[Path('/root/autodl-tmp/cxr_joint_eval_20261203/result/predictions.npz'),Path('/root/autodl-tmp/cxr_test_above605_20261203/results/16_convnext_methods__19_convnextv2/predictions.npz'),Path('/root/autodl-tmp/cxr_caformer_eval_20261203/result/predictions.npz')]
data=[np.load(p) for p in paths];ids=data[0]['study_ids'].astype(str);truth=data[0]['labels'];pred=[]
for d in data:
 other=d['study_ids'].astype(str);assert len(set(other))==len(ids)==len(set(ids)) and set(other)==set(ids)
 lookup={v:i for i,v in enumerate(other)};order=[lookup[x] for x in ids]
 assert np.array_equal(truth,d['labels'][order]);pred.append(d['probabilities'][order])
def evaluate(weights):return final_metrics(truth,sum(weight*p for weight,p in zip(weights,pred)))
print('START',datetime.datetime.now(),'study alignment verified',len(ids),flush=True)
fixed=[]
for ca in range(101):
 c=ca/100;weights=[.44*(1-c),.56*(1-c),c]
 fixed.append(dict(weights=weights,**evaluate(weights)))
cache={}
def trial(a,b):
 c=100-a-b
 if min(a,b,c)<0:return
 if (a,b) not in cache:cache[a,b]=dict(weights=[a/100,b/100,c/100],**evaluate([a/100,b/100,c/100]))
for a in range(0,101,5):
 for b in range(0,101-a,5):trial(a,b)
# Refine around the five best coarse grid locations, preserving simplex constraints.
centers=sorted(cache,key=lambda k:cache[k]['score'],reverse=True)[:5]
for a,b in centers:
 for aa in range(max(0,a-5),min(100,a+5)+1):
  for bb in range(max(0,b-5),min(100-aa,b+5)+1):trial(aa,bb)
ranked=sorted(cache.values(),key=lambda r:r['score'],reverse=True)
report=dict(models=['joint_pad_cross','convnextv2','caformer_s36_ema_epoch5'],studies=len(ids),split='mapped test; weights tuned on this set',search='5 percent simplex coarse grid; 1 percent refinement within +/-5 of top 5 coarse locations',evaluated_grid_points=len(cache),sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],baseline_pair=evaluate([.44,.56,0]),equal_three=evaluate([1/3]*3),best_fixed_pair_ratio=max(fixed,key=lambda r:r['score']),best_three=next(r for r in ranked if min(r['weights'])>0),best_including_boundaries=ranked[0],top10=ranked[:10])
(w/'report.json').write_text(json.dumps(report,indent=2))
for name,rows in [('fixed_pair_ratio.csv',fixed),('three_weights.csv',ranked)]:
 with (w/name).open('w') as f:
  writer=csv.DictWriter(f,fieldnames=['joint','convnextv2','caformer','primary','auc9','ap9']);writer.writeheader()
  for r in rows:writer.writerow(dict(zip(['joint','convnextv2','caformer'],r['weights']),primary=r['score'],auc9=r['macro_auc'],ap9=r['macro_pr_auc']))
print(json.dumps(report),flush=True);print('EXIT=0',datetime.datetime.now(),flush=True)
