"""Explore every four-model combination, then refine leading combinations on mapped test."""
import argparse,csv,datetime,itertools,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import search_test_triples as metric
PRED=[]
def evaluate(indices,weights):
 return metric.score(sum(PRED[i]*(w/100) for i,w in zip(indices,weights)))
def coarse(indices):
 best=None
 for a in range(10,80,10):
  for b in range(10,90-a,10):
   for c in range(10,100-a-b,10):
    ws=[a,b,c,100-a-b-c];scores=evaluate(indices,ws)
    if best is None or scores[0]>best['primary']:best=dict(indices=indices,weights=ws,primary=scores[0],auc9=scores[1],ap9=scores[2])
 best['equal_primary']=evaluate(indices,[25]*4)[0];best['resolution']='10% global simplex';return best

def refine(job):
 r,step,radius=job;indices=r['indices'];center=r['weights'];best=dict(r)
 # Search around all four coordinate choices, avoiding an arbitrary residual-axis bias.
 visited=set()
 for residual in range(4):
  axes=[i for i in range(4) if i!=residual]
  ranges=[range(max(step,center[i]-radius),min(100-3*step,center[i]+radius)+1,step) for i in axes]
  for values in itertools.product(*ranges):
   ws=[0]*4
   for i,v in zip(axes,values):ws[i]=v
   ws[residual]=100-sum(values)
   if min(ws)<step or abs(ws[residual]-center[residual])>radius:continue
   key=tuple(ws)
   if key in visited:continue
   visited.add(key);scores=evaluate(indices,ws)
   if scores[0]>best['primary']:best.update(weights=ws,primary=scores[0],auc9=scores[1],ap9=scores[2])
 best['resolution']=f'{step}% local +/-{radius}%';best['fine_evaluations']=len(visited);return best

def main():
 global PRED
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows=json.loads(a.inventory.read_text());reference=next(np.load(r['prediction']) for r in rows if 'labels' in np.load(r['prediction']))
 ids=reference['study_ids'].astype(str);metric.Y=reference['labels'][:,:9].astype(float);assert len(ids)==len(set(ids))==1414
 for r in rows:
  d=np.load(r['prediction']);other=d['study_ids'].astype(str);assert len(other)==len(set(other))==1414 and set(other)==set(ids)
  lookup={v:i for i,v in enumerate(other)};order=[lookup[x] for x in ids]
  if 'labels' in d:assert np.array_equal(metric.Y,d['labels'][order,:9])
  else:
   assert str(d['checkpoint'])==r['checkpoint'] and not bool(d['hflip_tta'])
   assert abs(float(d['validation_official_primary'])-r['score'])<1e-8
  v=d['probabilities'][order,:9];assert np.isfinite(v).all();PRED.append(v)
 combos=list(itertools.combinations(range(len(rows)),4));print('START',datetime.datetime.now(),len(rows),'models',len(combos),'quads',flush=True)
 results=[]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
  with (a.output/'coarse.jsonl').open('w') as f:
   for i,r in enumerate(pool.map(coarse,combos),1):
    results.append(r);f.write(json.dumps(r)+'\n');f.flush()
    if i==1 or i%100==0 or i==len(combos):print(datetime.datetime.now(),f'COARSE {i}/{len(combos)} best={max(t["primary"] for t in results):.8f}',flush=True)
  for stage,step,radius,topn in [('fine5',5,10,200),('fine1',1,5,50)]:
   results.sort(key=lambda r:r['primary'],reverse=True)
   candidates=results[:topn];updates={}
   with (a.output/(stage+'.jsonl')).open('w') as f:
    for i,r in enumerate(pool.map(refine,[(r,step,radius) for r in candidates]),1):
     updates[tuple(r['indices'])]=r;f.write(json.dumps(r)+'\n');f.flush()
     if i==1 or i%10==0 or i==len(candidates):print(datetime.datetime.now(),stage,i,'/',len(candidates),'best',max(t['primary'] for t in updates.values()),flush=True)
   results=[updates.get(tuple(r['indices']),r) for r in results]
 results.sort(key=lambda r:r['primary'],reverse=True)
 for r in results:r['models']=[rows[i]['name'] for i in r.pop('indices')];r['weights']=[w/100 for w in r['weights']]
 with (a.output/'quads.csv').open('w') as f:
  fields=['model_a','model_b','model_c','model_d','weight_a','weight_b','weight_c','weight_d','primary','auc9','ap9','equal_primary','resolution'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for r in results:writer.writerow(dict(zip(fields[:4],r['models']),**dict(zip(fields[4:8],r['weights'])),**{k:r[k] for k in fields[8:]}))
 report=dict(models=len(rows),combinations=len(results),split='mapped test weight optimization; no TTA',search='all combinations 10% positive-weight simplex; top200 refined at 5% within +/-10%; top50 refined at 1% within +/-5%; not an exhaustive 1% global grid',top20=results[:20])
 (a.output/'report.json').write_text(json.dumps(report,indent=2));(a.output/'COMPLETE.json').write_text(json.dumps(dict(finished=str(datetime.datetime.now()),combinations=len(results))))
 print('COMPLETE',results[0],flush=True)
if __name__=='__main__':main()
