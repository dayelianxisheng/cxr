import sys,json,hashlib,datetime
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path('/root/autodl-tmp');out=root/'cxr_test_val_selected_quad_20261203';out.mkdir(exist_ok=True)
print('START',datetime.datetime.now(),flush=True)
names=['16_convnext_methods__13_cross_view','16_convnext_methods__19_convnextv2','16_convnext_methods__17_head_rebalance','09_maxvit__tiny_384'];weights=[.26,.50,.10,.14]
rows={r['name']:r for r in json.loads((root/'cxr_triples_above60_20261203/inventory.json').read_text())};preds=[];sources=[]
for name in names:
 r=rows[name];path=Path(r['prediction']);d=np.load(path);other=d['study_ids'].astype(str)
 assert len(other)==len(set(other))==1414
 if not preds:ids=other;y=d['labels'][:,:9]
 assert set(ids)==set(other);lookup={v:i for i,v in enumerate(other)};order=[lookup[v] for v in ids]
 if 'labels' in d:assert np.array_equal(y,d['labels'][order,:9])
 else:
  assert str(d['checkpoint'])==r['checkpoint'] and not bool(d['hflip_tta'])
  assert abs(float(d['validation_official_primary'])-r['score'])<1e-8
 p=d['probabilities'][order];assert np.isfinite(p).all();preds.append(p);sources.append(dict(model=name,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
def evaluate(w):
 p=sum(v*x for v,x in zip(preds,w))[:,:9];auc=roc_auc_score(y,p,average='macro');ap=average_precision_score(y,p,average='macro');return dict(primary=(auc+ap)/2,auc9=auc,ap9=ap)
old=evaluate([.29,.31,.24,.16]);assert abs(old['primary']-.6049519296234986)<1e-10
report=dict(models=names,weights=weights,weight_origin='fixed from exhaustive validation-only 1% search',studies=1414,split='local mapped test',tta=False,metrics=evaluate(weights),previous_ratio_metrics=old,sources=sources)
(out/'report.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'predictions.npz',study_ids=ids,labels=y,probabilities=sum(v*x for v,x in zip(preds,weights)))
print('COMPLETE',datetime.datetime.now(),json.dumps(report),flush=True)
