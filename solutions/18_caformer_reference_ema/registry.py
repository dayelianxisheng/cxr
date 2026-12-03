from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUTPUT=Path('/home/hzq/resource/outputs/cxr-caformer-reference-ema-20261203')
MODELS={'caformer_s36':dict(timm='caformer_s36.sail_in22k_ft_in1k_384',size=384,batch=16,accumulation=1,backbone_lr=5e-5,head_lr=3e-4,loss='asl',sampling='random')}
