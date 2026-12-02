import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.methods import study_mixup, metadata_sampler, LabelQueryDecoder
from lib.pooling import ClassViewAttention, ChexFusionLite
from lib.losses import DistributionBalancedLoss, image_auxiliary_bce
from lib.config import ModelConfig
from lib.modeling import StudyClassifier


class MethodsTest(unittest.TestCase):
    def test_full_model_head_wiring(self):
        class TinyBackbone(nn.Module):
            num_features = 32
            def __init__(self):
                super().__init__()
                self.conv=nn.Conv2d(3,32,3,padding=1)
                self.classifier=nn.Linear(32,10)
            def get_classifier(self): return self.classifier
            def reset_classifier(self,*args,**kwargs): pass
            def forward_features(self,x): return self.conv(x)
            def forward(self,x): return self.forward_features(x).mean((2,3))
        ids=torch.tensor([[2,3],[2,0]])
        mask=ids!=0
        for kind in ['linear','class_view_attention','label_query','cross_view','chexfusion_lite']:
            with patch('timm.create_model',side_effect=lambda *a,**k:TinyBackbone()):
                config=ModelConfig(model_name='test',timm_name='convnext_base',in_chans=3,head_type=kind)
                model=StudyClassifier(config,pretrained=False)
            logits=model(torch.randn(2,2,3,8,8),ids,mask)
            self.assertEqual(tuple(logits.shape),(2,10))
            nn.functional.binary_cross_entropy_with_logits(logits,torch.ones_like(logits)).backward()
            self.assertTrue(torch.isfinite(model.backbone.conv.weight.grad).all())
            if kind=='linear':
                # The classification head returns raw logits (no extra sigmoid).
                with torch.no_grad():
                    model.head[-1].weight.zero_(); model.head[-1].bias.fill_(3.)
                torch.testing.assert_close(model(torch.randn(2,2,3,8,8),ids,mask),torch.full((2,10),3.))

    def test_mixup_layout_and_label_alignment(self):
        torch.manual_seed(1); np.random.seed(1)
        images = torch.arange(5.).view(5, 1, 1, 1, 1).expand(5, 2, 1, 4, 4).clone()
        labels = torch.arange(5.).view(5, 1).expand(5, 3).clone()
        ids = torch.tensor([[2, 0], [2, 0], [1, 3], [1, 3], [3, 0]])
        mask = ids != 0
        x, y, n = study_mixup(images, labels, ids, mask, .2)
        self.assertEqual(n, 4)
        torch.testing.assert_close(x[:, 0, 0, 0, 0], y[:, 0])
        torch.testing.assert_close(x[4], images[4])
        self.assertTrue((x[:2] <= 1).all() and (x[2:4] >= 2).all())

    def test_frontal_aux_ignores_lateral(self):
        logits = torch.zeros(2, 2, 3, requires_grad=True)
        mask = torch.tensor([[True, False], [False, False]])
        loss = image_auxiliary_bce(logits, torch.ones(2, 3), mask)
        loss.backward()
        self.assertTrue((logits.grad[0, 0] != 0).all())
        self.assertEqual(float(logits.grad[0, 1].abs().sum()+logits.grad[1].abs().sum()), 0)
        empty = image_auxiliary_bce(logits, torch.ones(2, 3), torch.zeros_like(mask))
        self.assertEqual(float(empty.detach()), 0)

    def test_patient_sampler_total_weight(self):
        ds = SimpleNamespace(study_ids=['a','b','c'], rows={
            'a':[{'Subject_id':'p1','source':'a'}], 'b':[{'Subject_id':'p1','source':'a'}],
            'c':[{'Subject_id':'p2','source':'b'}]})
        s=metadata_sampler(ds,'patient')
        self.assertEqual(float(s.weights[:2].sum()),float(s.weights[2]))

    def test_heads_ignore_padding_and_have_finite_gradients(self):
        torch.manual_seed(42)
        mask=torch.tensor([[True,False,False],[True,True,False]])
        for cls in [ClassViewAttention, ChexFusionLite, LabelQueryDecoder]:
            head=cls(32,10,0.).eval()
            shape=(2,3,4,32) if cls is LabelQueryDecoder else (2,3,32)
            x=torch.randn(shape,requires_grad=True)
            corrupted=x.detach().clone();corrupted[~mask]=10000
            torch.testing.assert_close(head(x,mask),head(corrupted,mask),rtol=1e-4,atol=1e-5)
            head(x,mask).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(float(x.grad[~mask].abs().sum()),0)

    def test_db_formula_and_logits_contract(self):
        freq=torch.tensor([2.,5.,8.]); y=torch.tensor([[1.,0.,1.],[0.,1.,0.],[0.,0.,0.]])
        z=torch.tensor([[1.,-2.,.3],[-.4,1.,-1.],[0.,0.,0.]],requires_grad=True)
        loss=DistributionBalancedLoss(freq,10)(z,y)
        repeat=(y/freq).sum(1,keepdim=True)
        w=torch.sigmoid(10*(1/freq/repeat.clamp_min(1e-12)-.9))+.1
        w=torch.where(repeat>0,w,torch.ones_like(w))
        adjusted=(z-torch.log(10/freq-1)*.025)*(y+(1-y)*2)
        # Independent stable Bernoulli NLL, no sigmoid before BCEWithLogits.
        nll=torch.nn.functional.softplus(adjusted)-y*adjusted
        ref=(2*(1-torch.exp(-nll))**2*nll*w*(y+(1-y)/2)).mean()
        torch.testing.assert_close(loss,ref)
        loss.backward();self.assertTrue(torch.isfinite(z.grad).all())


if __name__=='__main__':
    unittest.main()
