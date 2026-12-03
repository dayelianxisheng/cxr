# External 60.85 submission weights: fixed-protocol evaluation

Executed on T4. Val: 1559 studies; local mapped test: 1414 studies. Local mapped test is not the official hidden evaluation set.

Primary = 0.5 × (macro ROC AUC + macro average precision) on classes 1–9, reported ×100. No ratio search.

| Model | Val primary | Test primary |
|---|---:|---:|
| focalnet | 59.8821 | 58.1306 |
| caformer_s36 | 59.6848 | 57.7502 |
| fusion | 60.6742 | 59.1951 |

Fusion: FocalNet 25%, CAFormer S36 75%. Original 352 letterbox preprocessing with JPEG draft, maximum 3 frontal-first images per study. FP32 checkpoint storage; CUDA FP16 autocast; FP32 sigmoid/fusion. Used original submission CUDA Graph replay; all evaluated outputs matched direct branch fusion exactly. Weight hashes and data/cache hashes are in report.json.

Source architecture came from the supplied FocalNet25_CAFormer75_352代码.zip. Weights remain outside Git. Evaluation scripts require that original architecture package; paths in run_evaluation.py record the executed environment. Predictions are retained locally and on T4; reports and evaluation scripts are versioned.
