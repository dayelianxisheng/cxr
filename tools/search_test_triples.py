"""All candidate triples; 5% simplex grid followed by 1% local refinement.
This is an exploratory mapped-test fit, not an independent generalization estimate.
"""
import argparse,csv,datetime,hashlib,itertools,json,multiprocessing,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
PRED=[];Y=None

def score(p):
    auc=0.;ap=0.
    for c in range(9):
        order=np.argsort(-p[:,c],kind='stable');s=p[order,c];y=Y[order,c]
        end=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
        tp=np.cumsum(y)[end];fp=end+1-tp
        positives=tp[-1];negatives=fp[-1]
        assert positives>0 and negatives>0
        t=np.r_[0.,tp];f=np.r_[0.,fp]
        auc+=np.sum(np.diff(f)*(t[1:]+t[:-1])*.5)/(positives*negatives)
        ap+=np.sum(np.diff(t)*tp/(tp+fp))/positives
    return float((auc+ap)/18),float(auc/9),float(ap/9)

def triple(indices):
    pa,pb,pc=[PRED[i] for i in indices];cache={}
    def trial(a,b):
        c=100-a-b
        if min(a,b,c)<=0:return
        if (a,b) not in cache:cache[a,b]=score(pa*(a/100)+pb*(b/100)+pc*(c/100))
    for a in range(5,96,5):
        for b in range(5,100-a,5):trial(a,b)
    centers=sorted(cache,key=lambda k:cache[k][0],reverse=True)[:3]
    for a,b in centers:
        for aa in range(max(1,a-5),min(98,a+5)+1):
            for bb in range(max(1,b-5),min(99-aa,b+5)+1):trial(aa,bb)
    a,b=max(cache,key=lambda k:cache[k][0]);primary,auc,ap=cache[a,b]
    return dict(indices=indices,weights=[a/100,b/100,(100-a-b)/100],primary=primary,auc9=auc,ap9=ap,equal_primary=score((pa+pb+pc)/3)[0],evaluations=len(cache))

def main():
    global Y,PRED
    parser=argparse.ArgumentParser();parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);rows=json.loads(a.inventory.read_text());ids=None;provenance=[]
    # Labeled recent predictions establish the canonical study order and targets.
    for r in rows:
        d=np.load(r['prediction'])
        if 'labels' in d:
            ids=d['study_ids'].astype(str);Y=d['labels'][:,:9].astype(np.float64);break
    assert ids is not None and len(ids)==len(set(ids))==1414
    assert np.isin(Y,[0,1]).all()
    for r in rows:
        path=Path(r['prediction']);d=np.load(path);other=d['study_ids'].astype(str)
        assert len(set(other))==len(ids) and set(other)==set(ids),r['name']
        lookup={v:i for i,v in enumerate(other)};order=[lookup[x] for x in ids]
        if 'labels' in d:assert np.array_equal(Y,d['labels'][order,:9])
        else:
            assert not bool(d['hflip_tta'])
            assert str(d['checkpoint'])==r['checkpoint']
            assert abs(float(d['validation_official_primary'])-r['score'])<1e-8
        p=d['probabilities'][order,:9];assert np.isfinite(p).all();PRED.append(p)
        provenance.append(dict(model=r['name'],path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Verify optimized metrics against sklearn, including deliberately tied scores.
    rng=np.random.default_rng(42)
    for p in PRED[:5]+[np.round(PRED[0],1),rng.random(Y.shape)]:
        got=score(p);auc=np.mean([roc_auc_score(Y[:,i],p[:,i]) for i in range(9)]);ap=np.mean([average_precision_score(Y[:,i],p[:,i]) for i in range(9)])
        assert np.allclose(got,[(auc+ap)/2,auc,ap],rtol=0,atol=1e-12),(got,auc,ap)
    (a.output/'audit.json').write_text(json.dumps(dict(studies=len(ids),models=len(rows),metric_check='sklearn agreement atol 1e-12 including ties',sources=provenance),indent=2))
    combos=list(itertools.combinations(range(len(rows)),3));print(datetime.datetime.now(),'START',len(rows),'models',len(combos),'triples',flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        with (a.output/'progress.jsonl').open('a') as stream:
            for i,r in enumerate(pool.map(triple,combos),1):
                r['models']=[rows[j]['name'] for j in r.pop('indices')];results.append(r);stream.write(json.dumps(r)+'\n');stream.flush()
                if i%25==0 or i==1 or i==len(combos):print(datetime.datetime.now(),f'PROGRESS {i}/{len(combos)} best={max(t["primary"] for t in results):.8f}',flush=True)
    results.sort(key=lambda r:r['primary'],reverse=True)
    with (a.output/'triples.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['model_a','model_b','model_c','weight_a','weight_b','weight_c','primary','auc9','ap9','equal_primary']);writer.writeheader()
        for r in results:writer.writerow(dict(zip(['model_a','model_b','model_c'],r['models']),**dict(zip(['weight_a','weight_b','weight_c'],r['weights'])),**{k:r[k] for k in ['primary','auc9','ap9','equal_primary']}))
    (a.output/'report.json').write_text(json.dumps(dict(selection='completed single models val > 0.60 on official validation; exclude CV folds',split='mapped test weight optimization',search='all triples, positive weights only; 5% grid and 1% refinement +/-5% around top 3 coarse points per triple',models=len(rows),combinations=len(results),top20=results[:20]),indent=2))
    (a.output/'COMPLETE.json').write_text(json.dumps(dict(combinations=len(results),finished=str(datetime.datetime.now()))));print('COMPLETE',results[0],flush=True)
if __name__=='__main__':main()
