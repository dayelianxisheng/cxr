# CAFormer-S36 reference recipe + EMA

Source: user-supplied FocalNet25_CAFormer75_352代码.zip, code/train/{data,new_model,metrics,train}.py. Standalone CAFormer, no fusion or deployment.

Preserved: ImageNet22K→1K384 initialization (SHA256 in weights.json); original LayerNorm/view embedding/attention/linear head; 384 grayscale bicubic letterbox; max3 frontal-first views; nonfrontal drop .2; affine3deg/translate.015/scale.98–1.02; frontal-only horizontal flip .5; brightness.9–1.1, contrast.85–1.15, gamma.8–1.2 at p=.4; ASL gamma+1/gamma-4/clip.05; backbone LR5e-5/head3e-4; AdamW decay.05; one epoch linear warmup and 11 epoch cosine; max12 epochs, patience3, seed42.

Requested changes: physical batch16/accumulation1; EMA .999 initialized from model and updated each optimizer step. Early stop and best.pt use EMA score (weighted F1 tie-break); raw validation also logged. No TTA.

Resource adaptation: backbone gradient checkpointing, GPU allocator ceiling20GiB to leave headroom under project21GiB. No OOM batch reduction. Actual forward/backward/optimizer/checkpoint and 3-view smoke runs before training. A failure stops queue.

Uses audited original image paths; deterministic grayscale resize/pad online instead of the reference's equivalent 384 PNG cache. Training and validation stay isolated. Preparation verifies actual images and labels. Output: /home/hzq/resource/outputs/cxr-caformer-reference-ema-20261203. Queue waits for existing preprocess queue to release its lock. Does not alter existing runs.
