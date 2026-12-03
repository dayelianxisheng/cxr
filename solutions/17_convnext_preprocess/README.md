# ConvNeXt preprocessing ablations — 2026-12-03

Independent copy of solution 16. Anchor: 01_pad_full (validation primary 0.609349).
All runs start from public natural-image ConvNeXt Base 22K→1K weights, not the anchor checkpoint.
Same official train/validation split, seed 42, BCE, full-parameter training, max 10 epochs,
patience 2, effective batch 16, BF16, EMA. No test-based selection.

|Config|Change from anchor|
|---|---|
|01_pad640|Full-image pad, 640|
|02_pad768|Full-image pad, 768|
|03_crop_border448|Conservative near-black border crop, 5% margin, bicubic pad 448|
|04_no_affine448|Disable affine; retain horizontal flip|
|05_all_views448|All images in a study; deterministic ordering both phases (currently maximum 7)|
|06_global_local448|Each selected image becomes full image + four overlapping 65%-size native-image tiles; shared backbone and study attention|
|07_clahe_pair448|Each selected image becomes original + CLAHE (clipLimit=2, tileGridSize=8×8); shared backbone and study attention|
|08_safe_canvas448|Add 10% safety border on each side before resize; same canvas at validation; retain legacy affine|

Local/CLAHE branches retain study-level supervision only. They are shared-weight branches,
not independent backbones. Original view IDs repeat for derived representations.
No segmentation model or external data. Global-local uses up to 20 representations/study.
Safe canvas reduces effective resolution and must be judged as an ablation, not a guaranteed improvement.
All-view change affects 16 training studies; no validation study has >4 images.

## Run

`bash queues/convnext_preprocess_20261203.sh` on server 103.
Waits for all 15 prior 103 experiments and their queue lock. Runs 8 configs serially.
Output: `/home/hzq/resource/outputs/cxr-preprocess-20261203`.
Before each formal run: real largest-study forward/backward smoke batch16.
Only observed CUDA OOM permits batch 8/4/2/1 + accumulation 2/4/8/16.
Validation batch follows the successful physical batch. Cap 21GiB including 1GiB reserve.
Stop on other errors, preserve all failure logs, resume compatible last.pt.

`audit.py` verifies original manifest hashes, every image path, patient separation,
actual largest-study tensor shapes, study targets, finite values and deterministic evaluation.
Preview contains only training images. GPU smoke is deferred until the GPU is available.
Checkpoint config stores the resize mode so preprocessing is reproducible at inference.
MultiRepresentation must be used by this solution's dataset loader when exporting/evaluating.
