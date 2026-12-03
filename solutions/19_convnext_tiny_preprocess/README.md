# ConvNeXt Tiny preprocessing comparison

Five independent runs using convnext_tiny.fb_in22k_ft_in1k_384. 448 input, max four views, batch 16, BCE, EMA 0.999, ten epochs, early stopping patience two. Select checkpoints only on official validation.

Order: pad + cross-view, pad full, pad mild, RRC + cross-view, RRC control.

Windows launcher: queues/start_convnext_tiny_windows.ps1. Outputs: E:/data/outputs/cxr-tiny-20261204. Original datasets and HF cache remain on E:.
