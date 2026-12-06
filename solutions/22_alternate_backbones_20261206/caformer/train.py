import argparse,contextlib,fcntl,hashlib,json,math,os,random,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from registry import ROOT,MODELS,OUTPUT
from data import StudyDataset,audit_splits
from metrics import final_metrics
from model import StudyModel
from ranking_losses import matched_view_ranking_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
def create_model(name, weights):
 return StudyModel(name, weights)

def code_hash():
 return hashlib.sha256(b''.join(p.read_bytes() for p in sorted(ROOT.glob('*.py')))).hexdigest()

def atomic_json(path,value):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2));t.replace(path)

def atomic_torch(path,value):
 t=path.with_suffix(path.suffix+'.tmp')
 with t.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
 t.replace(path)

def source_for(name):
 record=json.loads((ROOT/'weights.json').read_text())[name]
 p=Path(record['path'])
 if not p.is_absolute():p=(ROOT/p).resolve()
 record['path']=str(p)
 with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 if digest!=record['sha256']:raise ValueError('Initialization checksum changed: '+name)
 return record

def seed_worker(worker):
 seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)

def loaders(name,folder,check=False):
 cfg=MODELS[name];tr=StudyDataset(folder/'train.csv',True,cfg['size']);va=StudyDataset(folder/'valid.csv',False,cfg['size'])
 gen=torch.Generator().manual_seed(42);sampler=None
 if cfg['sampling']=='class_aware':
  ys=np.asarray([[int(str(i) in set(tr.groups[s][0]['Predict_class'].split(';'))) for i in range(1,11)] for s in tr.ids])
  counts=ys.sum(0);cw=np.sqrt(max(counts.max(),1)/np.maximum(counts,1))
  weights=np.where(ys,cw[None],1).max(1).clip(max=2)
  sampler=WeightedRandomSampler(torch.from_numpy(weights),len(tr),replacement=True,generator=gen)
 kw=dict(batch_size=cfg['batch'],num_workers=2 if check else 6,pin_memory=True,persistent_workers=False,prefetch_factor=2,worker_init_fn=seed_worker)
 return DataLoader(tr,shuffle=sampler is None,sampler=sampler,generator=gen,**kw),DataLoader(va,shuffle=False,generator=torch.Generator().manual_seed(43),**kw),gen

def optimizer_for(model,cfg):
 backbone=[p for n,p in model.named_parameters() if n.startswith('backbone.')]
 heads=[p for n,p in model.named_parameters() if not n.startswith('backbone.')]
 return torch.optim.AdamW([dict(params=backbone,lr=cfg['backbone_lr'],base_lr=cfg['backbone_lr']),dict(params=heads,lr=cfg['head_lr'],base_lr=cfg['head_lr'])],weight_decay=.05)

class ASL(nn.Module):
 def forward(self,logits,y):
  pos=logits.float().sigmoid();neg=(1-pos+.05).clamp(max=1)
  loglike=y*pos.clamp_min(1e-8).log()+(1-y)*neg.clamp_min(1e-8).log()
  focus=((1-pos)*y+(1-neg)*(1-y)).pow(y+4*(1-y))
  return -(loglike*focus).mean()

def objective(cfg):
 if cfg['loss']=='bce':return nn.BCEWithLogitsLoss()
 if cfg['loss']=='legacy_asl':
  from training.pvt.utils import AsymmetricLoss
  return AsymmetricLoss()
 return ASL()

@torch.inference_mode()
def evaluate(model,loader,limit=0):
 model.eval();ys=[];ps=[];ids=[]
 for i,(images,views,mask,y,sid) in enumerate(loader):
  with torch.autocast('cuda',dtype=torch.float16):out=model(images.cuda(),views.cuda(),mask.cuda())
  ys.append(y.numpy());ps.append(out.float().sigmoid().cpu().numpy());ids.extend(sid)
  if limit and i+1>=limit:break
 return np.concatenate(ys),np.concatenate(ps),np.asarray(ids)

def last_state(model,optimizer,gen,epoch,best,stale,run,history,ema):
 return dict(model=model.state_dict(),ema=ema.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best=best,stale=stale,run=run,history=history,
  torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),loader_rng=gen.get_state())

def main():
 p=argparse.ArgumentParser();p.add_argument('name',choices=MODELS);p.add_argument('--check',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--batch',type=int,choices=(16,8),default=16);a=p.parse_args()
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Use the RTX4090 training server')
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(8)
 torch.cuda.set_per_process_memory_fraction(20*2**30/torch.cuda.get_device_properties(0).total_memory,0)
 cfg=MODELS[a.name];cfg.update(batch=a.batch,accumulation=16//a.batch);source=source_for(a.name)
 data=ROOT/('checks/data' if a.check else 'data')/str(cfg['size'])
 audit=audit_splits(data/'train.csv',data/'valid.csv')
 run=dict(name=a.name,config=cfg,seed=42,epochs=12,patience=3,gate=.5,mixup=False,ema=True,ema_decay=.999,tta=False,ranking='matched_top3',ranking_weight=.1,ranking_start_epoch=2,audit=audit,source=source,code_sha256=code_hash(),torch=str(torch.__version__))
 if a.preflight_only:
  print('DATA_AUDIT_PASS',audit,flush=True);return
 folder=OUTPUT/('checks' if a.check else 'runs')/(a.name+'_seed42_full')
 if (folder/'COMPLETE.json').exists():
  if json.loads((folder/'run.json').read_text())!=run:raise RuntimeError('Existing completed experiment differs; preserved')
  print('SKIP_COMPLETED',a.name);return
 if folder.exists() and not a.resume:raise FileExistsError('Existing experiment preserved; use explicit --resume: '+str(folder))
 folder.mkdir(parents=True,exist_ok=a.resume);atomic_json(folder/'run.json',run)
 tr,va,gen=loaders(a.name,data,a.check)
 with (OUTPUT/'gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
  if busy:raise RuntimeError('GPU is busy; no process was stopped: '+busy)
  model=create_model(a.name,Path(source['path'])).cuda();optimizer=optimizer_for(model,cfg);criterion=objective(cfg)
  model.backbone.set_grad_checkpointing(True)
  ema=AveragedModel(model,multi_avg_fn=get_ema_multi_avg_fn(.999))
  ema.update_parameters(model)
  start=0;best=(-1.,-1.);stale=0;history=[]
  if a.resume:
   saved=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
   if saved['run']!=run:raise ValueError('Resume configuration changed')
   model.load_state_dict(saved['model'],strict=True);ema.load_state_dict(saved['ema']);optimizer.load_state_dict(saved['optimizer'])
   start=saved['epoch'];best=tuple(saved['best']);stale=saved['stale'];history=saved['history']
   torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng']);gen.set_state(saved['loader_rng'])
   if (folder/'best.pt').exists() and torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['epoch']>start:raise RuntimeError('Uncommitted newer best checkpoint preserved; inspect before resume')
  for epoch in range(start,1 if a.check else 12):
   model.train();optimizer.zero_grad(set_to_none=True);begin=time.monotonic();loss_sum=0.;seen=0;rank_pairs=0
   for i,(images,views,mask,y,_) in enumerate(tr):
    progress=epoch+(i+1)/len(tr);factor=progress if progress<=1 else .5*(1+math.cos(math.pi*(progress-1)/11))
    for g in optimizer.param_groups:g['lr']=g['base_lr']*factor
    images,views,mask,y=images.cuda(),views.cuda(),mask.cuda(),y.cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):out=model(images,views,mask)
    loss=criterion(out.float(),y)
    if a.check or epoch>=1:
     rank_loss,pairs=matched_view_ranking_loss(out,y,views,mask)
     loss=loss+0.1*rank_loss
     rank_pairs+=int(pairs.sum().item())
    divisor=min(cfg['accumulation'],len(tr)-(i//cfg['accumulation'])*cfg['accumulation'])
    (loss/divisor).backward()
    if (i+1)%cfg['accumulation']==0 or i+1==len(tr) or a.check:
     torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();ema.update_parameters(model);optimizer.zero_grad(set_to_none=True)
    loss_sum+=loss.item()*len(y);seen+=len(y)
    if i%50==0 or i+1==len(tr):print(a.name,'epoch',epoch+1,'batch',i+1,'/',len(tr),'loss',round(loss.item(),5),'rank_pairs',rank_pairs,'sec',round(time.monotonic()-begin,1),flush=True)
    if a.check:break
   if a.check:
    if rank_pairs<=0:raise RuntimeError('No matched ranking pairs in smoke batch')
    worst=images[:,0:1].expand(-1,3,-1,-1,-1).contiguous().cuda()
    v=torch.ones((len(worst),3),dtype=torch.long,device='cuda');m=torch.ones_like(v,dtype=torch.bool)
    model.train()
    with torch.autocast('cuda',dtype=torch.bfloat16):out=model(worst,v,m)
    criterion(out.float(),y.cuda()).backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
     for count in (1,2,3):
      selected=m.clone();selected[:,count:]=False;changed=worst.clone();changed[:,count:]=123
      if not torch.allclose(model(worst,v,selected).float(),model(changed,v,selected).float(),atol=1e-5,rtol=1e-5):raise ValueError('Invalid view slots affect output')
   y,raw,ids=evaluate(model,va,limit=1 if a.check else 0)
   _,prob,_=evaluate(ema.module,va,limit=1 if a.check else 0)
   if not np.isfinite(prob).all():raise ValueError('Nonfinite validation')
   if a.check:
    path=folder/'roundtrip.pt';atomic_torch(path,last_state(model,optimizer,gen,1,best,stale,run,[],ema))
    saved=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(saved['model'],strict=True);ema.load_state_dict(saved['ema']);optimizer.load_state_dict(saved['optimizer'])
    y2,p2,ids2=evaluate(ema.module,va,limit=1)
    if not np.array_equal(ids,ids2) or not np.allclose(prob,p2,atol=1e-6,rtol=1e-5):raise ValueError('Checkpoint roundtrip differs')
    path.unlink()
    atomic_json(folder/'PASS.json',dict(status='PASS',code_sha256=code_hash(),source_sha256=source['sha256'],real_forward_backward_optimizer=True,validation=True,checkpoint_optimizer_roundtrip=True,rank_pairs=rank_pairs,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,finished=time.time()))
    print('SMOKE_PASS',a.name,flush=True);return
   metrics=final_metrics(y,prob);rank=(metrics['score'],metrics['weighted_f1']);improved=rank>best
   best,stale=(rank,0) if improved else (best,stale+1)
   record=dict(raw_metrics=final_metrics(y,raw),epoch=epoch+1,train_loss=loss_sum/seen,rank_pairs=rank_pairs,seconds=time.monotonic()-begin,**metrics);history.append(record)
   if improved:
    atomic_torch(folder/'best.pt',dict(model=ema.module.state_dict(),weights_source='ema',name=a.name,size=cfg['size'],run=run,epoch=epoch+1,metrics=metrics,preprocessing='letterbox_bicubic_full'))
    temp=folder/'valid_predictions.tmp.npz';np.savez_compressed(temp,labels=y,probabilities=prob,study_ids=ids);temp.replace(folder/'valid_predictions.npz')
   atomic_torch(folder/'last.pt',last_state(model,optimizer,gen,epoch+1,best,stale,run,history,ema))
   temp=folder/'history.tmp';temp.write_text(''.join(json.dumps(r)+'\n' for r in history));temp.replace(folder/'history.jsonl')
   print(json.dumps(record),flush=True)
   if stale>=3:break
  atomic_json(folder/'COMPLETE.json',dict(best_score=best[0],weighted_f1=best[1],epochs=len(history),finished=time.time()))
  print('FORMAL_COMPLETE',a.name,flush=True)
if __name__=='__main__':main()
