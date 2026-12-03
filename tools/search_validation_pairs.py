"""Search every eligible validation pair: 5% coarse grid, then 1% local refinement."""
import argparse,csv,itertools,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rows=json.loads(a.inventory.read_text());out=a.output;out.mkdir(parents=True,exist_ok=True)
models=[];reference=None;truth=None
for r in rows:
 d=np.load(r['prediction']);ids=d['study_ids'].astype(str)
 assert len(set(ids))==len(ids)==1559
 if reference is None:reference=sorted(ids)
 assert set(ids)==set(reference)
 idx={v:i for i,v in enumerate(ids)};order=[idx[v] for v in reference]
 y=d['labels'][order];pred=d['probabilities'][order]
 if truth is None:truth=y
 assert np.array_equal(truth,y),r['name']
 assert np.isfinite(pred).all()
 models.append((r['name'],pred))
def metric(pred):
 auc=np.mean([roc_auc_score(truth[:,i],pred[:,i]) for i in range(9)])
 ap=np.mean([average_precision_score(truth[:,i],pred[:,i]) for i in range(9)])
 return float((auc+ap)/2),float(auc),float(ap)
singles=[dict(model=n,primary=metric(v)[0]) for n,v in models]
results=[]
for (na,pa),(nb,pb) in itertools.combinations(models,2):
 cache={}
 def trial(w):
  if w not in cache:cache[w]=metric(pa*(w/100)+pb*(1-w/100))
  return cache[w][0]
 for w in range(5,100,5):trial(w)
 best=max(cache,key=lambda w:cache[w][0])
 for w in range(max(1,best-4),min(99,best+4)+1):trial(w)
 best=max(cache,key=lambda w:cache[w][0]);score,auc,ap=cache[best]
 results.append(dict(model_a=na,model_b=nb,weight_a=best/100,weight_b=1-best/100,primary=score,auc9=auc,ap9=ap,equal_primary=trial(50)))
 print(json.dumps(results[-1]),flush=True)
results.sort(key=lambda x:x['primary'],reverse=True)
for name,data in [('pairs.csv',results),('singles.csv',singles)]:
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(out/'report.json').write_text(json.dumps(dict(models=len(models),pairs=len(results),studies=1559,selection='original best validation primary > 0.59; completed runs; fixed official validation only',search='5% coarse weights and +/-4% at 1% resolution; endpoints excluded',top=results[:20]),indent=2))
(out/'COMPLETE.json').write_text(json.dumps(dict(models=len(models),pairs=len(results))))
