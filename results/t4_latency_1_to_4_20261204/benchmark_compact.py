import argparse,csv,json,time,random,sys,hashlib,platform,subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import cv2
from PIL import Image
from torchvision.transforms import Compose
sys.path.insert(0,'/root/autodl-tmp/cxr_joint_eval_20261203')
from lib.config import ModelConfig
from lib.modeling import StudyClassifier
from lib.transforms import make_transforms
sys.path.insert(0,'/root/autodl-tmp/cxr_caformer_eval_20261203')
from data import CXRTransform,select_rows,VIEWS
from model import StudyModel
import importlib.util
spec=importlib.util.spec_from_file_location('trt_runtime','/root/autodl-tmp/cxr_val_quad_submission_20261203/code/model.py')
trtmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(trtmod)
BASE=Path('/root/autodl-tmp'); E=BASE/'cxr_triple_caformer_export_20261203'; Q=BASE/'cxr_val_quad_submission_20261203/model'; M=BASE/'cxr_test_above605_20261203'
MODELS={
 'joint':(BASE/'cxr_joint_eval_20261203/best.pt',E/'joint_sm75_fp16.engine'),
 'pad':(M/'16_convnext_methods__01_pad_full.pt',E/'pad_full_sm75_fp16.engine'),
 'cross':(M/'16_convnext_methods__13_cross_view.pt',Q/'cross_view_sm75_fp16.engine'),
 'head':(M/'16_convnext_methods__17_head_rebalance.pt',Q/'head_rebalance_sm75_int8.engine'),
 'ca':(BASE/'cxr_caformer_eval_20261203/best.pt',E/'caformer_sm75_fp16.engine'),
 'maxvit':(BASE/'cxr_t4_work/models/09_maxvit/tiny_384/tiny_384/best.pt',Q/'maxvit_sm75_fp16.engine')}
# Existing 4-model weights without CA are renormalized for timing-only 3-model case.
CASES={'1':{'joint':1.},'2':{'joint':.46,'pad':.54},'3':{'cross':.4/.95,'head':.35/.95,'maxvit':.2/.95},'4':{'cross':.4,'head':.35,'ca':.05,'maxvit':.2}}

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

class Branch:
 def __init__(self,name,backend):
  self.name=name;self.backend=backend;cp,ep=MODELS[name];state=torch.load(cp,map_location='cpu',weights_only=False)
  if name=='ca':
   self.size=384;self.maximum=3;self.key=('ca-letterbox',384,'imagenet');self.transform=CXRTransform(False,384)
   model=StudyModel('caformer_s36');model.load_state_dict(state['model'],strict=True)
  else:
   cfg=ModelConfig(**state['config']);self.size=cfg.image_size;self.maximum=cfg.max_images
   self.key=(cfg.resize_mode,cfg.image_size,cfg.normalization)
   self.transform=make_transforms(cfg.image_size,False,cfg.normalization,resize_mode=cfg.resize_mode,geometry='none')
   model=StudyClassifier(cfg,pretrained=False);model.load_state_dict(state['model_state_dict'],strict=True)
   assert cfg.head_type in ('linear','cross_view') and cfg.pooling=='attention'
   assert not any((getattr(model,k,None) is not None) for k in ['ap_single_head','layout_residual','quality_residual_scale'])
  if name == 'ca':
   def geometry(image):
    scale = self.size / max(image.size)
    resized = image.resize(tuple(max(1, round(v * scale)) for v in image.size), Image.Resampling.BICUBIC)
    canvas = Image.new('L', (self.size, self.size), 0)
    canvas.paste(resized, ((self.size-resized.width)//2, (self.size-resized.height)//2))
    return canvas
   self.geometry = geometry
   normalizer = self.transform.normalize
  else:
   self.geometry = Compose(self.transform.transforms[:-3])
   normalizer = self.transform.transforms[-1]
  gray = Image.fromarray(np.tile(np.arange(256,dtype=np.uint8),(193,1)))
  values=torch.arange(256,dtype=torch.float32).unsqueeze(1)/255
  table=(values-torch.tensor(normalizer.mean))/torch.tensor(normalizer.std)
  normalized = table[torch.from_numpy(np.array(self.geometry(gray))).long()].permute(2,0,1)
  torch.testing.assert_close(normalized,self.transform(gray),rtol=0,atol=0)
  self.table=table.cuda()
  self.model=model.cuda().eval().requires_grad_(False)
  self.info=dict(checkpoint=str(cp),sha256=digest(cp),image_size=self.size,max_views=self.maximum,preprocess=self.key,parameters=sum(p.numel() for p in model.parameters()))
  if backend.startswith('trt'):
   self.engine=trtmod.DirectTensorRTStudy(ep,self.size,4 if name=='ca' else self.maximum)
   self.info.update(engine=str(ep),engine_bytes=ep.stat().st_size,engine_sha256=digest(ep),engine_precision='INT8' if name=='head' else 'FP16')
  self.graphs={};self.parity=[]
  stream=torch.cuda.Stream()
  for n in range(1,self.maximum+1):
   x=torch.rand(n,3,self.size,self.size,device='cuda');v=torch.arange(n,device='cuda')%5
   mask=torch.ones(1,n,device='cuda',dtype=torch.bool)
   with torch.autocast('cuda',dtype=torch.float16):
    expected=self.model(x[None],v[None],mask).float().sigmoid().reshape(-1)
   actual=self.direct(x,v);delta=(actual-expected).abs().max().item()
   assert delta<.003,(name,n,'wrapper parity',delta)
   if backend=='graph':
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     for _ in range(3):self.direct(x,v)
    torch.cuda.current_stream().wait_stream(stream)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):out=self.direct(x,v)
    g.replay();torch.cuda.synchronize()
    err=(out-actual).abs().max().item();assert err<.0001,(name,n,'graph',err)
    self.graphs[n]=(g,x,v,out)
   elif backend.startswith('trt'):
    out=self.execute(x,v);err=(out-actual).abs().max().item()
   else:err=0.
   self.parity.append(dict(views=n,wrapper_max_abs=delta,backend_max_abs=err))
  print('BRANCH_READY',name,json.dumps(self.info),json.dumps(self.parity),flush=True)
  if backend.startswith('trt'):del self.model;torch.cuda.empty_cache()
 def direct(self,x,v):
  m=self.model
  with torch.autocast('cuda',dtype=torch.float16):
   f=m.backbone(x)
   if self.name=='ca':
    f=m.norm(f)+m.view_embedding(v);score=m.attention(f).float().squeeze(-1)
    pooled=(f.float()*score.softmax(0).unsqueeze(-1)).sum(0,keepdim=True)
   else:
    f=(f+m.view_embedding(v))[None];mask=torch.ones(1,len(x),device='cuda',dtype=torch.bool)
    if m.view_mixer is not None:
     mixed=m.view_mixer(f,src_key_padding_mask=~mask);f=f+torch.tanh(m.view_mixer_scale)*(mixed-f)
    pooled=m.pool(f,mask)
   return m.head(pooled).float().sigmoid().reshape(-1)
 def execute(self,x,v):
  if self.backend=='eager':return self.direct(x,v)
  if self.backend=='graph':
   g,sx,sv,out=self.graphs[len(x)];sx.copy_(x);sv.copy_(v);g.replay();return out
  e=self.engine;n=len(x);e.images[:n].copy_(x);e.view_ids[:n].copy_(v)
  assert e.context.set_input_shape('images',tuple(x.shape));assert e.context.set_input_shape('view_ids',(n,))
  assert e.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
  return e.logits[0].float().sigmoid()
 def select(self,rows):return select_rows(rows,False) if self.name=='ca' else rows[:self.maximum]

@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--case',choices=CASES,required=True);ap.add_argument('--backend',choices=['eager','graph','trt','trt_streams'],required=True);ap.add_argument('--decode',choices=['full','draft','half'],nargs='+',default=['draft']);ap.add_argument('--samples',type=int,default=100);ap.add_argument('--repeats',type=int,default=1);ap.add_argument('--workers',type=int,default=1);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 a.output.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.backends.mha.set_fastpath_enabled(False);torch.backends.cudnn.benchmark=False
 print('START',time.strftime('%FT%T'),platform.node(),sys.argv,flush=True)
 print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],text=True),flush=True)
 branches={k:Branch(k,a.backend) for k in CASES[a.case]}
 root=BASE/'cxr_t4_work/data/cxr_test_20261025';meta=root/'test_merge.csv';groups=defaultdict(list)
 for r in csv.DictReader(meta.open()):groups[r['Study_id']].append(r)
 order=list(groups);random.Random(2026).shuffle(order);order=order[:5+a.samples];assert len(order)==5+a.samples
 report=dict(case=a.case,backend=a.backend,workers=a.workers,weights=CASES[a.case],branches={k:dict(b.info,parity=b.parity) for k,b in branches.items()},seed=2026,warmup=5,n_samples=a.samples,study_ids=order,meta_sha256=digest(meta),repeats=[],notes='Compact grayscale transfer and exact FP32 lookup normalization. No TTA; original sizes/transforms/view caps; shared CPU preprocessing; GPU inputs shared per preprocessing and selected image sequence; TRT head uses existing INT8 engine. JPEG draft is lossy relative to full decoding; scores not evaluated.')
 pool=ThreadPoolExecutor(max_workers=a.workers)
 streams={k:torch.cuda.Stream() for k in branches} if a.backend=='trt_streams' else {}
 def predict(sid,decode_mode):
  rows=groups[sid];prepared={};decoded={};outs=[];gpu={};selections={k:b.select(rows) for k,b in branches.items()}
  target=max(b.size for b in branches.values())
  work={}
  for name,branch in branches.items():
   for row in selections[name]:
    _,transforms=work.setdefault(row['Dicom_id'],(row,{}))
    transforms[branch.key]=branch
  def prepare(item):
   image_id,(row,transforms)=item
   path=root/'test'/row['Subject_id']/sid/(image_id+'.jpg')
   with Image.open(path) as source:
    use_half=(decode_mode=='half' and source.format=='JPEG' and max(source.size)>=target*2)
    if not use_half:
     if decode_mode=='draft':source.draft('L',(target,target))
     image=source.convert('L')
   if use_half:
    pixels=cv2.imread(str(path),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if pixels is None:raise OSError(f'Cannot decode {path}')
    image=Image.fromarray(pixels)
   return image_id,{key:np.array(branch.geometry(image),dtype=np.uint8) for key,branch in transforms.items()}
  decoded=dict(pool.map(prepare,work.items())) if a.workers>1 else dict(map(prepare,work.items()))
  for name,branch in branches.items():
   selected=selections[name]
   ids=tuple(row['Dicom_id'] for row in selected)
   key=(branch.key,ids)
   if key not in prepared:
    gray=torch.from_numpy(np.stack([decoded[image_id][branch.key] for image_id in ids]))
    views=torch.tensor([VIEWS.get(row.get('ViewPosition','').strip().upper(),4) for row in selected])
    prepared[key]=(gray,views)
  start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
  start.record()
  for k,b in branches.items():
   seq=selections[k];key=(b.key,tuple(r['Dicom_id'] for r in seq))
   if key not in gpu:
    gray,views=prepared[key]
    gpu[key]=(b.table[gray.cuda().long()].permute(0,3,1,2).contiguous(),views.cuda())
   if streams:
    stream=streams[k];stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     outs.append(b.execute(*gpu[key])*CASES[a.case][k])
   else:outs.append(b.execute(*gpu[key])*CASES[a.case][k])
  for stream in streams.values():torch.cuda.current_stream().wait_stream(stream)
  out=torch.stack(outs).sum(0);end.record();p=out.cpu().numpy();end.synchronize()
  assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)),(sid,p)
  return p,start.elapsed_time(end)
 for rep in range(a.repeats):
  for draft in (a.decode if rep%2==0 else list(reversed(a.decode))):
   for sid in order[:5]:predict(sid,draft)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[];gpu_times=[]
   with (a.output/f'{a.case}_{a.backend}_{draft}_{rep}.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['Study_id','Predict_class','Probability','Gate'])
    for i,sid in enumerate(order[5:]):
     torch.cuda.synchronize();t=time.perf_counter();p,gpu_ms=predict(sid,draft)
     writer.writerows((sid,j+1,float(v),.5 if i==0 and j==0 else '') for j,v in enumerate(p));f.flush()
     times.append((time.perf_counter()-t)*1000);gpu_times.append(gpu_ms)
     if (i+1)%25==0:print('PROGRESS',a.case,a.backend,'draft',draft,'repeat',rep+1,i+1,'mean_ms',round(np.mean(times),3),flush=True)
   r=dict(draft=draft,repeat=rep+1,avg_cost=float(np.mean(times)),p95=float(np.percentile(times,95)),std_ms=float(np.std(times)),gpu_including_h2d_ms=float(np.mean(gpu_times)),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,n_fail=0,times_ms=times)
   report['repeats'].append(r);(a.output/f'{a.case}_{a.backend}.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:v for k,v in r.items() if k!='times_ms'}),flush=True)
 print('COMPLETE',time.strftime('%FT%T'),flush=True)
if __name__=='__main__':main()
