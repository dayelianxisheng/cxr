# 胸片实验结果

这里只提交小型指标汇总和实验结论。checkpoint、逐样本预测及测试集结果不进入 Git。

总榜已合并 [12 月 6 日训练结果](training_20261206/README.md)。另有 7 组 Train+Val 固定轮数重训，记录在当日结果页。

## 官方 Val 单模型总排名

收录 103、Windows 和云机共 **108 个**已完成训练且有独立验证成绩的单模型，含 2026-12-06 新增 28 个。官方验证集为 1,559 个 study，主指标按前九类 Macro AUROC 与 Macro AP 的均值从高到低排序。表中指标按百分数展示。

| 排名 | 主机 | 方案 | 最佳轮 | Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---:|---|---|---:|---:|---:|---:|
| 1 | Windows | [`joint_448_matched_top3`](../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_matched_top3.yaml) | 5 | 61.5156 | 81.0803 | 41.9508 |
| 2 | 28389 | [`matched_top3`](../solutions/21_joint_ranking_20261206/cloud_matched/configs/matched_top3.yaml) | 5 | 61.4927 | 81.3491 | 41.6363 |
| 3 | Windows | [`joint_448_top3_prior_smoothing`](../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_top3_prior_smoothing.yaml) | 5 | 61.4504 | 81.2116 | 41.6891 |
| 4 | 103 | [`joint_448_colabel_top3`](../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_colabel_top3.yaml) | 4 | 61.4475 | 81.0310 | 41.8641 |
| 5 | Windows | [`joint_448_top3_late_decay`](../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_top3_late_decay.yaml) | 4 | 61.4396 | 81.0857 | 41.7934 |
| 6 | Windows | [`joint_448_ap_weighted_top3`](../solutions/21_joint_ranking_20261206/windows_ap/configs/joint_448_ap_weighted_top3.yaml) | 5 | 61.3722 | 81.1127 | 41.6317 |
| 7 | 103 | [`joint_448_pneumonia_pos125_top3`](../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_pneumonia_pos125_top3.yaml) | 4 | 61.2791 | 80.9898 | 41.5684 |
| 8 | 28389 | [`matched_stratified`](../solutions/21_joint_ranking_20261206/cloud_matched/configs/matched_stratified.yaml) | 5 | 61.2237 | 81.0929 | 41.3545 |
| 9 | 103 | `17_convnext_preprocess/00_pad448_cross_view` | 5 | 61.1883 | 80.8883 | 41.4882 |
| 10 | 28389 | [`caformer_s36_seed42_full`](../solutions/22_alternate_backbones_20261206/caformer/registry.py) | 5 | 61.1815 | 81.0747 | 41.2883 |
| 11 | 103 | `17_convnext_preprocess/02_pad768` | 5 | 61.1811 | 81.0204 | 41.3419 |
| 12 | 103 | [`joint_448_colabel_top3_pneumonia_pos125`](../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_colabel_top3_pneumonia_pos125.yaml) | 5 | 61.1760 | 80.9764 | 41.3756 |
| 13 | 28389 | [`joint_448__weighted_asl`](../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__weighted_asl.yaml) | 5 | 61.0715 | 80.9937 | 41.1493 |
| 14 | 28389 | [`tiny_pad_mild_448__weighted_asl`](../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__weighted_asl.yaml) | 5 | 61.0540 | 80.7350 | 41.3729 |
| 15 | 28389 | [`convnext_tiny_448_clahe_top3`](../solutions/22_alternate_backbones_20261206/timm/configs/convnext_tiny_448_clahe_top3.yaml) | 5 | 61.0486 | 80.8914 | 41.2057 |
| 16 | 37523 | [`joint_448__bce_ranking`](../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__bce_ranking.yaml) | 5 | 61.0314 | 81.2996 | 40.7631 |
| 17 | 37523 | [`joint_448__weighted_bce`](../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__weighted_bce.yaml) | 4 | 61.0311 | 80.8299 | 41.2322 |
| 18 | 37523 | [`joint_448__asl_1_4`](../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__asl_1_4.yaml) | 5 | 61.0161 | 81.0748 | 40.9575 |
| 19 | Windows | `19_convnext_tiny_preprocess/02_pad_mild` | 5 | 60.9826 | 81.0684 | 40.8968 |
| 20 | 37523 | [`focalnet_small_lrf_352_pad_top3`](../solutions/22_alternate_backbones_20261206/timm/configs/focalnet_small_lrf_352_pad_top3.yaml) | 6 | 60.9762 | 80.8680 | 41.0844 |
| 21 | 28389 | [`joint_448__ral`](../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__ral.yaml) | 5 | 60.9395 | 80.9901 | 40.8889 |
| 22 | Windows | `19_convnext_tiny_preprocess/00_pad_cross` | 5 | 60.9378 | 81.0206 | 40.8551 |
| 23 | 103 | `16_convnext_methods/01_pad_full` | 4 | 60.9349 | 80.8527 | 41.0172 |
| 24 | Windows | `convnext_tiny__pad448_mild_rrc` | 5 | 60.8911 | 80.9469 | 40.8353 |
| 25 | Windows | `convnext_tiny__pad448_random_clahe` | 5 | 60.8910 | 80.8372 | 40.9447 |
| 26 | 28389 | [`tiny_pad_mild_448__ral`](../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__ral.yaml) | 6 | 60.8597 | 80.6792 | 41.0401 |
| 27 | 103 | `17_convnext_preprocess/07_clahe_pair448` | 4 | 60.8216 | 80.6101 | 41.0331 |
| 28 | 103 | `17_convnext_preprocess/06_global_local448` | 4 | 60.8007 | 80.8853 | 40.7160 |
| 29 | Windows | `19_convnext_tiny_preprocess/01_pad_full` | 5 | 60.7990 | 81.1508 | 40.4471 |
| 30 | 103 | `17_convnext_preprocess/01_pad640` | 4 | 60.7677 | 80.8307 | 40.7047 |
| 31 | 103 | `16_convnext_methods/13_cross_view` | 5 | 60.7550 | 80.7232 | 40.7869 |
| 32 | 103 | `17_convnext_preprocess/03_crop_border448` | 5 | 60.7141 | 80.4727 | 40.9554 |
| 33 | 37523 | [`tiny_pad_mild_448__asl_1_4`](../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__asl_1_4.yaml) | 6 | 60.6886 | 80.3221 | 41.0551 |
| 34 | 103 | `17_convnext_preprocess/05_all_views448` | 4 | 60.6749 | 80.6640 | 40.6857 |
| 35 | Windows | `20_pad_backbone_comparison/01_maxvit_tiny_pad` | 5 | 60.6747 | 80.5044 | 40.8450 |
| 36 | 37523 | [`tiny_pad_mild_448__bce_ranking`](../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__bce_ranking.yaml) | 5 | 60.6582 | 80.6387 | 40.6777 |
| 37 | 103 | `17_convnext_preprocess/04_no_affine448` | 4 | 60.6344 | 80.6069 | 40.6618 |
| 38 | 103 | `16_convnext_methods/02_pad_mild` | 4 | 60.6257 | 80.6828 | 40.5687 |
| 39 | 103 | `16_convnext_methods/19_convnextv2` | 5 | 60.6021 | 80.4727 | 40.7316 |
| 40 | 37523 | [`tiny_pad_mild_448__weighted_bce`](../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__weighted_bce.yaml) | 5 | 60.5665 | 80.5450 | 40.5880 |
| 41 | 103 | `16_convnext_methods/17_head_rebalance` | 1 | 60.5661 | 80.5655 | 40.5668 |
| 42 | 103 | `16_convnext_methods/00_control` | 4 | 60.5407 | 80.5200 | 40.5614 |
| 43 | Windows | `16_convnext_methods/25_asl` | 4 | 60.5298 | 80.4486 | 40.6111 |
| 44 | 103 | `17_convnext_preprocess/08_safe_canvas448` | 5 | 60.4607 | 80.1748 | 40.7466 |
| 45 | 103 | `12_nfnet/nfnet_f0` | 6 | 60.4423 | 80.4406 | 40.4439 |
| 46 | Windows | `16_convnext_methods/07_frontal_aux` | 4 | 60.3988 | 80.3831 | 40.4144 |
| 47 | Windows | `16_convnext_methods/23_bce_sqrt_weight` | 4 | 60.3901 | 80.5168 | 40.2633 |
| 48 | 103 | `CAFormer-S36 384 + EMA` | 5 | 60.3604 | 80.5429 | 40.1779 |
| 49 | 28389 | [`maxvit_tiny_448_pad_matched_top3`](../solutions/22_alternate_backbones_20261206/maxvit/configs/maxvit_tiny_448_pad_matched_top3.yaml) | 5 | 60.3546 | 80.1503 | 40.5588 |
| 50 | Windows | `20_pad_backbone_comparison/00_caformer_s36_pad_cross` | 5 | 60.3348 | 80.5772 | 40.0925 |
| 51 | 103 | `01_convnext_baseline/base_448_rrc4_bce` | 4 | 60.3214 | 80.3837 | 40.2591 |
| 52 | Windows | `16_convnext_methods/04_small_erasing` | 5 | 60.3198 | 80.1053 | 40.5343 |
| 53 | 103 | `16_convnext_methods/11_class_view` | 4 | 60.3136 | 80.3182 | 40.3089 |
| 54 | Windows | `16_convnext_methods/09_single_dual` | 4 | 60.3002 | 80.1139 | 40.4865 |
| 55 | 103 | `convnext_tiny__pad768_cross` | 5 | 60.2871 | 80.3172 | 40.2569 |
| 56 | Windows | `19_convnext_tiny_preprocess/03_rrc_cross` | 5 | 60.2540 | 80.3806 | 40.1273 |
| 57 | Windows | `16_convnext_methods/08_frontal_aux_drop` | 4 | 60.2070 | 80.1000 | 40.3141 |
| 58 | Windows | `16_convnext_methods/10_ap_intensity` | 4 | 60.1992 | 80.1599 | 40.2386 |
| 59 | 103 | `07_swin/swinv2_base` | 6 | 60.1634 | 80.4842 | 39.8425 |
| 60 | Windows | `16_convnext_methods/05_study_mixup` | 4 | 60.1266 | 80.1603 | 40.0930 |
| 61 | Windows | `16_convnext_methods/06_view_dropout` | 4 | 60.0767 | 80.1237 | 40.0296 |
| 62 | Windows | `16_convnext_methods/03_strong_intensity` | 4 | 60.0461 | 80.1865 | 39.9057 |
| 63 | 103 | `09_maxvit/tiny_384` | 5 | 60.0451 | 80.2243 | 39.8658 |
| 64 | Windows | `vit_small__pad448_mild_rrc` | 7 | 60.0127 | 79.8376 | 40.1879 |
| 65 | 103 | [`vit_small__pad768_cross__asl_1_4`](../solutions/24_loss_runs_20261206/vit/configs/vit_small__pad768_cross__asl_1_4.yaml) | 7 | 59.9917 | 79.8724 | 40.1109 |
| 66 | Windows | `20_pad_backbone_comparison/01_maxvit_tiny_pad_cross` | 6 | 59.9487 | 80.2058 | 39.6916 |
| 67 | Windows | `20_pad_backbone_comparison/00_caformer_s36_pad` | 5 | 59.9401 | 80.0360 | 39.8443 |
| 68 | 103 | `16_convnext_methods/12_label_query` | 5 | 59.9295 | 79.4023 | 40.4567 |
| 69 | 103 | `01_convnext_baseline/base` | 5 | 59.8971 | 79.9524 | 39.8417 |
| 70 | 103 | `vit_small__pad768_cross` | 6 | 59.8734 | 79.8012 | 39.9457 |
| 71 | 28389 | [`joint_448__db`](../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__db.yaml) | 5 | 59.8662 | 80.1392 | 39.5932 |
| 72 | Windows | `20_pad_backbone_comparison/02_swin_small_pad` | 7 | 59.8580 | 80.2988 | 39.4172 |
| 73 | Windows | `19_convnext_tiny_preprocess/04_rrc_control` | 5 | 59.8258 | 80.3617 | 39.2899 |
| 74 | 103 | `16_convnext_methods/18_imagenet1k` | 5 | 59.8228 | 79.9747 | 39.6709 |
| 75 | 37523 | [`regnety_016_384_pad_top3`](../solutions/22_alternate_backbones_20261206/timm/configs/regnety_016_384_pad_top3.yaml) | 4 | 59.7489 | 79.8872 | 39.6106 |
| 76 | 103 | [`vit_small__pad768_cross__ral`](../solutions/24_loss_runs_20261206/vit/configs/vit_small__pad768_cross__ral.yaml) | 6 | 59.7489 | 79.7942 | 39.7035 |
| 77 | 28389 | [`tiny_pad_mild_448__db`](../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__db.yaml) | 6 | 59.7275 | 79.9958 | 39.4593 |
| 78 | Windows | `16_convnext_methods/16_source_sampling` | 3 | 59.6056 | 79.7963 | 39.4150 |
| 79 | Windows | `16_convnext_methods/24_sqrt_sampling` | 3 | 59.6039 | 79.6060 | 39.6018 |
| 80 | 103 | `06_efficientnet/b5` | 4 | 59.5591 | 79.5541 | 39.5641 |
| 81 | Windows | `20_pad_backbone_comparison/02_swin_small_pad_cross` | 7 | 59.5400 | 79.9568 | 39.1233 |
| 82 | 103 | `16_convnext_methods/14_chexfusion_lite` | 5 | 59.5263 | 79.6571 | 39.3955 |
| 83 | 103 | `01_convnext_baseline/tiny` | 6 | 59.4874 | 79.7412 | 39.2337 |
| 84 | 103 | `01_convnext_baseline/base_448_rrc4` | 4 | 59.4626 | 79.8820 | 39.0431 |
| 85 | 103 | `06_efficientnet/b6` | 3 | 59.4491 | 79.7756 | 39.1226 |
| 86 | 103 | `vit_tiny__pad768_cross` | 8 | 59.2959 | 79.4054 | 39.1864 |
| 87 | 103 | `11_regnet/regnety_8gf` | 4 | 59.1156 | 79.5366 | 38.6945 |
| 88 | 103 | `07_swin/swin_small` | 6 | 59.1100 | 79.3140 | 38.9060 |
| 89 | 103 | `08_vit/small` | 7 | 59.0421 | 79.3293 | 38.7549 |
| 90 | Windows | `vit_tiny__clahe_pair448` | 6 | 58.9687 | 79.4683 | 38.4692 |
| 91 | Windows | `vit_tiny__pad448_cross` | 8 | 58.9648 | 78.9948 | 38.9349 |
| 92 | 103 | `vit_tiny__pad768` | 7 | 58.9418 | 79.2315 | 38.6521 |
| 93 | Windows | `16_convnext_methods/15_patient_sampling` | 3 | 58.9222 | 79.4718 | 38.3725 |
| 94 | 103 | `07_swin/swin_tiny` | 7 | 58.9135 | 78.9406 | 38.8864 |
| 95 | Windows | `vit_tiny__pad448_mild_rrc` | 7 | 58.9021 | 79.4033 | 38.4009 |
| 96 | 103 | `16_convnext_methods/20_regional_only` | 5 | 58.8715 | 79.6325 | 38.1105 |
| 97 | Windows | `vit_tiny__pad448_random_clahe` | 8 | 58.7849 | 79.1309 | 38.4390 |
| 98 | 云机 | `vit_base__pad448_cross` | 7 | 58.5841 | 78.9729 | 38.1953 |
| 99 | 云机 | `vit_base__pad448_random_clahe` | 8 | 58.5565 | 79.0314 | 38.0816 |
| 100 | 云机 | `vit_base__pad448_mild_rrc` | 8 | 58.4599 | 78.9122 | 38.0075 |
| 101 | 103 | `08_vit/base` | 8 | 58.4193 | 78.8857 | 37.9529 |
| 102 | 103 | `06_efficientnet/b3` | 4 | 58.3752 | 78.9695 | 37.7810 |
| 103 | 103 | `06_efficientnet/b2` | 4 | 58.2305 | 78.7063 | 37.7547 |
| 104 | 103 | `06_efficientnet/b0` | 5 | 58.1214 | 78.5783 | 37.6645 |
| 105 | 103 | `06_efficientnet/b4` | 4 | 58.0946 | 78.7499 | 37.4393 |
| 106 | 103 | `06_efficientnet/b1` | 5 | 58.0107 | 78.5222 | 37.4991 |
| 107 | 103 | `10_densenet/densenet121` | 6 | 57.4927 | 78.1227 | 36.8628 |
| 108 | 103 | `16_convnext_methods/21_added_only` | 6 | 57.4651 | 78.2718 | 36.6583 |

数据来源：[103 历史验证](server103_national_validation_20261204.md)、[Windows 历史验证](windows_national_validation_20261204.tsv)、[12 月 5 日逐轮指标](training_20261205/metrics.json)、[12 月 6 日逐轮指标](training_20261206/metrics.json)。

## 患者级交叉验证各折

各折使用各自的患者划分，以下按各折验证主指标排序。

| 排名 | 主机 | 方案 | 最佳轮 | Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 103 | `16_convnext_methods/22_cv_fold1` | 5 | 60.9572 | 81.2227 | 40.6917 |
| 2 | 103 | `16_convnext_methods/22_cv_fold0` | 4 | 60.5053 | 81.0153 | 39.9953 |
| 3 | 103 | `16_convnext_methods/22_cv_fold2` | 4 | 59.4385 | 80.1807 | 38.6963 |

## 12 月 5 日训练中间快照

以下为 2026-12-05T19:55+08:00 的历史中间成绩。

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
