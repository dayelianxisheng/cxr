# Full-image pad backbone comparison

CAFormer S36, MaxViT Tiny, Swin Small. Each uses attention pooling and a separate cross-view experiment. All inputs 448, max 4 views, ImageNet normalization, full pad BICUBIC. BCE, EMA 0.999, batch16, patience2, maximum10epochs. Windows serial queue waits for the entire Tiny queue to finish. Existing original-image audit is reused. Only official validation selects checkpoints.
