import subprocess,json,time,datetime,hashlib
from pathlib import Path
w=Path('/root/autodl-tmp/cxr_reference6085_20261203');py='/root/miniconda3/bin/python'
def run(cmd,log):
 print('COMMAND',json.dumps(cmd),flush=True)
 with (w/log).open('a') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 print('EXIT',r.returncode,datetime.datetime.now(),flush=True)
 if r.returncode:raise RuntimeError(str(cmd))
print('START',datetime.datetime.now(),flush=True)
if not (w/'test_cache.json').exists():run([py,'-u',str(w/'code/prepare_eval_cache.py'),'--manifest','/root/autodl-tmp/cxr_t4_work/data/cxr_test_20261025/test_manifest.csv','--image-root','/root/autodl-tmp/cxr_t4_work/data/cxr_test_20261025','--labels','/root/autodl-tmp/cxr_t4_work/data/cxr_label_mapping_20261127/test_study_labels.csv','--output',str(w/'test_cache.npz')],'test_cache.log')
print('WAIT existing triple TTA before GPU evaluation',flush=True)
while not Path('/root/autodl-tmp/cxr_triple_tta_20261203/COMPLETE.json').exists():time.sleep(10)
for split in ('test','val'):
 print('WAIT_CACHE',split,flush=True)
 while not (w/(split+'_cache.json')).exists():time.sleep(10)
 metadata=json.loads((w/(split+'_cache.json')).read_text());assert hashlib.sha256((w/(split+'_cache.npz')).read_bytes()).hexdigest()==metadata['cache_sha256']
 assert metadata['studies']==(1414 if split=='test' else 1559)
 if not (w/split/'report.json').exists():run([py,'-u',str(w/'code/evaluate_cache.py'),'--cache',str(w/(split+'_cache.npz')),'--output',str(w/split)],split+'.log')
 report=json.loads((w/split/'report.json').read_text());print('RESULT',split,report['focalnet']['score'],report['caformer_s36']['score'],report['fusion']['score'],flush=True)
(w/'COMPLETE.json').write_text(json.dumps(dict(finished=str(datetime.datetime.now()))));print('COMPLETE',flush=True)
