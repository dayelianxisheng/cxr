# 胸片实验结果

这里只提交小型指标汇总和实验结论。checkpoint、逐样本预测及测试集结果不进入 Git。

最新训练记录见 [2026-12-06 训练结果](training_20261206/README.md)。下方总排名为 12 月 5 日快照。

## 官方 Val 单模型总排名

收录 103、Windows 和云机共 **80 个**已完成训练的单模型，含 2026-12-05 新增 14 个。官方验证集为 1,559 个 study，主指标按前九类 Macro AUROC 与 Macro AP 的均值从高到低排序。表中指标按百分数展示。

| 排名 | 主机 | 方案 | 最佳轮 | Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 103 | `17_convnext_preprocess/00_pad448_cross_view` | 5 | 61.1883 | 80.8883 | 41.4882 |
| 2 | 103 | `17_convnext_preprocess/02_pad768` | 5 | 61.1811 | 81.0204 | 41.3419 |
| 3 | Windows | `19_convnext_tiny_preprocess/02_pad_mild` | 5 | 60.9826 | 81.0684 | 40.8968 |
| 4 | Windows | `19_convnext_tiny_preprocess/00_pad_cross` | 5 | 60.9378 | 81.0206 | 40.8551 |
| 5 | 103 | `16_convnext_methods/01_pad_full` | 4 | 60.9349 | 80.8527 | 41.0172 |
| 6 | Windows | `convnext_tiny__pad448_mild_rrc` | 5 | 60.8911 | 80.9469 | 40.8353 |
| 7 | Windows | `convnext_tiny__pad448_random_clahe` | 5 | 60.8910 | 80.8372 | 40.9447 |
| 8 | 103 | `17_convnext_preprocess/07_clahe_pair448` | 4 | 60.8216 | 80.6101 | 41.0331 |
| 9 | 103 | `17_convnext_preprocess/06_global_local448` | 4 | 60.8007 | 80.8853 | 40.7160 |
| 10 | Windows | `19_convnext_tiny_preprocess/01_pad_full` | 5 | 60.7990 | 81.1508 | 40.4471 |
| 11 | 103 | `17_convnext_preprocess/01_pad640` | 4 | 60.7677 | 80.8307 | 40.7047 |
| 12 | 103 | `16_convnext_methods/13_cross_view` | 5 | 60.7550 | 80.7232 | 40.7869 |
| 13 | 103 | `17_convnext_preprocess/03_crop_border448` | 5 | 60.7141 | 80.4727 | 40.9554 |
| 14 | 103 | `17_convnext_preprocess/05_all_views448` | 4 | 60.6749 | 80.6640 | 40.6857 |
| 15 | Windows | `20_pad_backbone_comparison/01_maxvit_tiny_pad` | 5 | 60.6747 | 80.5044 | 40.8450 |
| 16 | 103 | `17_convnext_preprocess/04_no_affine448` | 4 | 60.6344 | 80.6069 | 40.6618 |
| 17 | 103 | `16_convnext_methods/02_pad_mild` | 4 | 60.6257 | 80.6828 | 40.5687 |
| 18 | 103 | `16_convnext_methods/19_convnextv2` | 5 | 60.6021 | 80.4727 | 40.7316 |
| 19 | 103 | `16_convnext_methods/17_head_rebalance` | 1 | 60.5661 | 80.5655 | 40.5668 |
| 20 | 103 | `16_convnext_methods/00_control` | 4 | 60.5407 | 80.5200 | 40.5614 |
| 21 | Windows | `16_convnext_methods/25_asl` | 4 | 60.5298 | 80.4486 | 40.6111 |
| 22 | 103 | `17_convnext_preprocess/08_safe_canvas448` | 5 | 60.4607 | 80.1748 | 40.7466 |
| 23 | 103 | `12_nfnet/nfnet_f0` | 6 | 60.4423 | 80.4406 | 40.4439 |
| 24 | Windows | `16_convnext_methods/07_frontal_aux` | 4 | 60.3988 | 80.3831 | 40.4144 |
| 25 | Windows | `16_convnext_methods/23_bce_sqrt_weight` | 4 | 60.3901 | 80.5168 | 40.2633 |
| 26 | 103 | `CAFormer-S36 384 + EMA` | 5 | 60.3604 | 80.5429 | 40.1779 |
| 27 | Windows | `20_pad_backbone_comparison/00_caformer_s36_pad_cross` | 5 | 60.3348 | 80.5772 | 40.0925 |
| 28 | 103 | `01_convnext_baseline/base_448_rrc4_bce` | 4 | 60.3214 | 80.3837 | 40.2591 |
| 29 | Windows | `16_convnext_methods/04_small_erasing` | 5 | 60.3198 | 80.1053 | 40.5343 |
| 30 | 103 | `16_convnext_methods/11_class_view` | 4 | 60.3136 | 80.3182 | 40.3089 |
| 31 | Windows | `16_convnext_methods/09_single_dual` | 4 | 60.3002 | 80.1139 | 40.4865 |
| 32 | 103 | `convnext_tiny__pad768_cross` | 5 | 60.2871 | 80.3172 | 40.2569 |
| 33 | Windows | `19_convnext_tiny_preprocess/03_rrc_cross` | 5 | 60.2540 | 80.3806 | 40.1273 |
| 34 | Windows | `16_convnext_methods/08_frontal_aux_drop` | 4 | 60.2070 | 80.1000 | 40.3141 |
| 35 | Windows | `16_convnext_methods/10_ap_intensity` | 4 | 60.1992 | 80.1599 | 40.2386 |
| 36 | 103 | `07_swin/swinv2_base` | 6 | 60.1634 | 80.4842 | 39.8425 |
| 37 | Windows | `16_convnext_methods/05_study_mixup` | 4 | 60.1266 | 80.1603 | 40.0930 |
| 38 | Windows | `16_convnext_methods/06_view_dropout` | 4 | 60.0767 | 80.1237 | 40.0296 |
| 39 | Windows | `16_convnext_methods/03_strong_intensity` | 4 | 60.0461 | 80.1865 | 39.9057 |
| 40 | 103 | `09_maxvit/tiny_384` | 5 | 60.0451 | 80.2243 | 39.8658 |
| 41 | Windows | `vit_small__pad448_mild_rrc` | 7 | 60.0127 | 79.8376 | 40.1879 |
| 42 | Windows | `20_pad_backbone_comparison/01_maxvit_tiny_pad_cross` | 6 | 59.9487 | 80.2058 | 39.6916 |
| 43 | Windows | `20_pad_backbone_comparison/00_caformer_s36_pad` | 5 | 59.9401 | 80.0360 | 39.8443 |
| 44 | 103 | `16_convnext_methods/12_label_query` | 5 | 59.9295 | 79.4023 | 40.4567 |
| 45 | 103 | `01_convnext_baseline/base` | 5 | 59.8971 | 79.9524 | 39.8417 |
| 46 | 103 | `vit_small__pad768_cross` | 6 | 59.8734 | 79.8012 | 39.9457 |
| 47 | Windows | `20_pad_backbone_comparison/02_swin_small_pad` | 7 | 59.8580 | 80.2988 | 39.4172 |
| 48 | Windows | `19_convnext_tiny_preprocess/04_rrc_control` | 5 | 59.8258 | 80.3617 | 39.2899 |
| 49 | 103 | `16_convnext_methods/18_imagenet1k` | 5 | 59.8228 | 79.9747 | 39.6709 |
| 50 | Windows | `16_convnext_methods/16_source_sampling` | 3 | 59.6056 | 79.7963 | 39.4150 |
| 51 | Windows | `16_convnext_methods/24_sqrt_sampling` | 3 | 59.6039 | 79.6060 | 39.6018 |
| 52 | 103 | `06_efficientnet/b5` | 4 | 59.5591 | 79.5541 | 39.5641 |
| 53 | Windows | `20_pad_backbone_comparison/02_swin_small_pad_cross` | 7 | 59.5400 | 79.9568 | 39.1233 |
| 54 | 103 | `16_convnext_methods/14_chexfusion_lite` | 5 | 59.5263 | 79.6571 | 39.3955 |
| 55 | 103 | `01_convnext_baseline/tiny` | 6 | 59.4874 | 79.7412 | 39.2337 |
| 56 | 103 | `01_convnext_baseline/base_448_rrc4` | 4 | 59.4626 | 79.8820 | 39.0431 |
| 57 | 103 | `06_efficientnet/b6` | 3 | 59.4491 | 79.7756 | 39.1226 |
| 58 | 103 | `vit_tiny__pad768_cross` | 8 | 59.2959 | 79.4054 | 39.1864 |
| 59 | 103 | `11_regnet/regnety_8gf` | 4 | 59.1156 | 79.5366 | 38.6945 |
| 60 | 103 | `07_swin/swin_small` | 6 | 59.1100 | 79.3140 | 38.9060 |
| 61 | 103 | `08_vit/small` | 7 | 59.0421 | 79.3293 | 38.7549 |
| 62 | Windows | `vit_tiny__clahe_pair448` | 6 | 58.9687 | 79.4683 | 38.4692 |
| 63 | Windows | `vit_tiny__pad448_cross` | 8 | 58.9648 | 78.9948 | 38.9349 |
| 64 | 103 | `vit_tiny__pad768` | 7 | 58.9418 | 79.2315 | 38.6521 |
| 65 | Windows | `16_convnext_methods/15_patient_sampling` | 3 | 58.9222 | 79.4718 | 38.3725 |
| 66 | 103 | `07_swin/swin_tiny` | 7 | 58.9135 | 78.9406 | 38.8864 |
| 67 | Windows | `vit_tiny__pad448_mild_rrc` | 7 | 58.9021 | 79.4033 | 38.4009 |
| 68 | 103 | `16_convnext_methods/20_regional_only` | 5 | 58.8715 | 79.6325 | 38.1105 |
| 69 | Windows | `vit_tiny__pad448_random_clahe` | 8 | 58.7849 | 79.1309 | 38.4390 |
| 70 | 云机 | `vit_base__pad448_cross` | 7 | 58.5841 | 78.9729 | 38.1953 |
| 71 | 云机 | `vit_base__pad448_random_clahe` | 8 | 58.5565 | 79.0314 | 38.0816 |
| 72 | 云机 | `vit_base__pad448_mild_rrc` | 8 | 58.4599 | 78.9122 | 38.0075 |
| 73 | 103 | `08_vit/base` | 8 | 58.4193 | 78.8857 | 37.9529 |
| 74 | 103 | `06_efficientnet/b3` | 4 | 58.3752 | 78.9695 | 37.7810 |
| 75 | 103 | `06_efficientnet/b2` | 4 | 58.2305 | 78.7063 | 37.7547 |
| 76 | 103 | `06_efficientnet/b0` | 5 | 58.1214 | 78.5783 | 37.6645 |
| 77 | 103 | `06_efficientnet/b4` | 4 | 58.0946 | 78.7499 | 37.4393 |
| 78 | 103 | `06_efficientnet/b1` | 5 | 58.0107 | 78.5222 | 37.4991 |
| 79 | 103 | `10_densenet/densenet121` | 6 | 57.4927 | 78.1227 | 36.8628 |
| 80 | 103 | `16_convnext_methods/21_added_only` | 6 | 57.4651 | 78.2718 | 36.6583 |

数据来源：[103 历史验证](server103_national_validation_20261204.md)、[Windows 历史验证](windows_national_validation_20261204.tsv)、[12 月 5 日逐轮指标](training_20261205/metrics.json)。

## 患者级交叉验证各折

各折使用各自的患者划分，以下按各折验证主指标排序。

| 排名 | 主机 | 方案 | 最佳轮 | Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 103 | `16_convnext_methods/22_cv_fold1` | 5 | 60.9572 | 81.2227 | 40.6917 |
| 2 | 103 | `16_convnext_methods/22_cv_fold0` | 4 | 60.5053 | 81.0153 | 39.9953 |
| 3 | 103 | `16_convnext_methods/22_cv_fold2` | 4 | 59.4385 | 80.1807 | 38.6963 |

## 未完成训练的中间结果

下面是 2026-12-05T19:55+08:00 快照中尚未完成的实验。

| 主机 | 方案 | 已验证轮数 | 当前最佳轮 | 当前最佳 Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---|---|---:|---:|---:|---:|---:|
| Windows | `vit_small__pad768_cross__asl` | 5 | 5 | 58.9907 | 79.3108 | 38.6706 |
| 云机 | `vit_base__clahe_pair448` | 6 | 6 | 58.8922 | 79.2173 | 38.5671 |
| 103 | `vit_small__pad768_cross__db` | 6 | 6 | 58.7521 | 79.3215 | 38.1826 |
| 103 | `vit_small__pad768` | 3 | 3 | 57.9342 | 78.2194 | 37.6490 |
| Windows | `vit_small__pad448_random_clahe` | 2 | 2 | 56.3329 | 77.2593 | 35.4066 |

## 其他结果索引

- [官方 Val 融合搜索完整排名](val_ensemble_search_20261204/report.json)，共 1,012 个 2–4 模型组合。
- [103 历史实验清单](server103_history_audit_20261204.tsv)和 [Windows 历史实验清单](windows_history_audit_20261204.tsv)记录其他数据划分与评价口径。
- [12 月 5 日训练和损失函数方案](../solutions/20_pad_backbone_comparison/README.md)。
