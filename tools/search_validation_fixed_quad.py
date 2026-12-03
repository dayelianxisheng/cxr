"""Exhaustive 1%-step validation-only simplex search for four fixed models."""
import argparse,datetime,hashlib,json,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
import search_test_triples as metric
P=[]
NAMES=['16_convnext_methods__13_cross_view','16_convnext_methods__19_convnextv2','16_convnext_methods__17_head_rebalance','09_maxvit__tiny_384']
def evaluate(w):
 s=metric.score(sum(p*(x/100) for p,x in zip(P,w)))
 return dict(weights=[x/100 for x in w],primary=s[0],auc9=s[1],ap9=s[2])
def block(a):
 best=None;n=0
 for b in range(101-a):
  for c in range(101-a-b):
   r=evaluate([a,b,c,100-a-b-c]);n+=1
   if best is None or r['primary']>best['primary']:best=r
 return n,best

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 print('START',datetime.datetime.now(),flush=True);sources=[];ids=None
 for name in NAMES:
  p=args.input/(name+'.npz');d=np.load(p);other=d['study_ids'].astype(str)
  assert len(other)==len(set(other))==1559
  if ids is None:ids=other;metric.Y=d['labels'][:,:9].astype(float)
  assert set(other)==set(ids);lookup={v:i for i,v in enumerate(other)};order=[lookup[x] for x in ids]
  assert np.array_equal(metric.Y,d['labels'][order,:9]);v=d['probabilities'][order,:9];assert np.isfinite(v).all();P.append(v)
  sources.append(dict(model=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 assert np.isin(metric.Y,[0,1]).all()
 for p in P+[np.round(P[0],1)]:
  auc=roc_auc_score(metric.Y,p,average='macro');ap=average_precision_score(metric.Y,p,average='macro');assert np.allclose(metric.score(p),[(auc+ap)/2,auc,ap],atol=1e-12,rtol=0)
 baseline=evaluate([29,31,24,16]);assert abs(baseline['primary']-.6143838395095866)<1e-10
 best=None;count=0
 with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
  for i,(n,r) in enumerate(pool.map(block,range(101)),1):
   count+=n
   if best is None or r['primary']>best['primary']:best=r
   if i==1 or i%10==0:print('PROGRESS',i,'/101',count,best,flush=True)
 assert count==176851
 report=dict(models=NAMES,split='official validation',studies=1559,tta=False,search='exhaustive 1% nonnegative simplex including zero-weight boundaries',evaluations=count,best=best,previous_fixed_ratio=baseline,equal_weights=evaluate([25]*4),sources=sources)
 (args.output/'report.json').write_text(json.dumps(report,indent=2));(args.output/'COMPLETE.json').write_text(json.dumps(dict(finished=str(datetime.datetime.now()))));print('COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
