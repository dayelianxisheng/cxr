# Validation reference

The current DirectTRT submission has aligned validation predictions for 1,559 studies. Metrics below use the new primary metric:

`official_primary = 0.5 * macro_auc_9 + 0.5 * macro_average_precision_9`

| Model | Weight | Macro AUC-10 | Macro AUC-9 | Macro AP-9 | Official primary |
|---|---:|---:|---:|---:|---:|
| ConvNeXt Small | 1.00 | 0.813774 | 0.806609 | 0.392322 | 0.599466 |
| CAFormer S18 | 1.00 | 0.802256 | 0.793336 | 0.386441 | 0.589889 |
| ConvNeXt Small + CAFormer S18 | 0.51 / 0.49 | 0.816709 | 0.809327 | 0.402079 | **0.605703** |

The newly selected external-test ensemble cannot yet be evaluated as a validation ensemble because per-study validation predictions were not retained for every component. Available single-model training metrics are:

| Model | Best epoch | Macro AUC-10 | Macro AUC-9 | Macro AP-9 | Official primary |
|---|---:|---:|---:|---:|---:|
| ConvNeXt Base 448 RRC4 | 4 | 0.807221 | 0.798820 | 0.390431 | 0.594626 |
| RegNetY-8GF | 4 | 0.803709 | 0.795366 | 0.386945 | 0.591156 |

Exact validation fusion requires aligned per-study predictions from all ensemble components; individual aggregate metrics cannot be combined to recover it.
