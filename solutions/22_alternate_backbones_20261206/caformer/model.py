import torch
from torch import nn
import timm
from safetensors import safe_open
from registry import MODELS


class StudyModel(nn.Module):
    def __init__(self,name,weights=None):
        super().__init__()
        cfg=MODELS[name]
        options=dict(num_classes=0)
        if name in ('dinov2_s','eva02_s'):options['img_size']=cfg['size']
        if weights:options['pretrained_cfg_overlay']=dict(file=str(weights),hf_hub_id=None)
        self.backbone=timm.create_model(cfg['timm'],pretrained=weights is not None,**options)
        if weights:
            compared=0
            with safe_open(str(weights),framework='pt',device='cpu') as source:
                keys=set(source.keys())
                for key,value in self.backbone.state_dict().items():
                    if key in keys and value.numel()>100:
                        original=source.get_tensor(key)
                        if original.shape!=value.shape:continue  # legitimate positional interpolation
                        if not torch.equal(value.cpu(),original.to(value.dtype)):
                            raise ValueError('Backbone initialization differs: '+key)
                        compared+=1
                        if compared==3:break
            if compared<3:raise ValueError('Cannot verify pretrained backbone tensors')
        dim=self.backbone.num_features
        self.norm=nn.LayerNorm(dim)
        self.view_embedding=nn.Embedding(5,dim,padding_idx=0)
        nn.init.zeros_(self.view_embedding.weight)
        self.attention=nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Linear(128,1))
        self.head=nn.Linear(dim,10)

    def forward(self,images,views,mask):
        b,v=mask.shape
        if not mask.any(dim=1).all():raise ValueError('Every study must have an image')
        encoded=self.backbone(images[mask])
        if encoded.ndim!=2:raise ValueError(f'Expected pooled features, got {encoded.shape}')
        full=encoded.new_zeros(b,v,encoded.shape[-1])
        full[mask]=encoded
        full=self.norm(full)+self.view_embedding(views)
        score=self.attention(full).float().squeeze(-1).masked_fill(~mask,-torch.inf)
        pooled=(full.float()*score.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        return self.head(pooled)
