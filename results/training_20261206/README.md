# 2026-12-06 胸片训练结果

汇总 103、Windows 和两台训练云机截至北京时间 23:14 的 35 组已完成训练。28 组在官方验证集（1,559 个 study）上有指标，7 组用合并开发集按固定轮数重训。以下数值按百分数展示，主指标为前九类 Macro AUROC 和 Macro AP 的均值。

## 官方验证集

| 排名 | 主机 | 方案 | 最佳轮 | 完成轮数 | Val 主指标 | Macro AUROC-9 | Macro AP-9 |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Windows | [`joint_448_matched_top3`](../../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_matched_top3.yaml) | 5 | 7 | 61.5156 | 81.0803 | 41.9508 |
| 2 | 28389 | [`matched_top3`](../../solutions/21_joint_ranking_20261206/cloud_matched/configs/matched_top3.yaml) | 5 | 7 | 61.4927 | 81.3491 | 41.6363 |
| 3 | Windows | [`joint_448_top3_prior_smoothing`](../../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_top3_prior_smoothing.yaml) | 5 | 7 | 61.4504 | 81.2116 | 41.6891 |
| 4 | 103 | [`joint_448_colabel_top3`](../../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_colabel_top3.yaml) | 4 | 6 | 61.4475 | 81.0310 | 41.8641 |
| 5 | Windows | [`joint_448_top3_late_decay`](../../solutions/21_joint_ranking_20261206/windows_ablation/configs/joint_448_top3_late_decay.yaml) | 4 | 6 | 61.4396 | 81.0857 | 41.7934 |
| 6 | Windows | [`joint_448_ap_weighted_top3`](../../solutions/21_joint_ranking_20261206/windows_ap/configs/joint_448_ap_weighted_top3.yaml) | 5 | 7 | 61.3722 | 81.1127 | 41.6317 |
| 7 | 103 | [`joint_448_pneumonia_pos125_top3`](../../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_pneumonia_pos125_top3.yaml) | 4 | 6 | 61.2791 | 80.9898 | 41.5684 |
| 8 | 28389 | [`matched_stratified`](../../solutions/21_joint_ranking_20261206/cloud_matched/configs/matched_stratified.yaml) | 5 | 7 | 61.2237 | 81.0929 | 41.3545 |
| 9 | 28389 | [`caformer_s36_seed42_full`](../../solutions/22_alternate_backbones_20261206/caformer/registry.py) | 5 | 8 | 61.1815 | 81.0747 | 41.2883 |
| 10 | 103 | [`joint_448_colabel_top3_pneumonia_pos125`](../../solutions/21_joint_ranking_20261206/colabel/configs/joint_448_colabel_top3_pneumonia_pos125.yaml) | 5 | 7 | 61.1760 | 80.9764 | 41.3756 |
| 11 | 28389 | [`joint_448__weighted_asl`](../../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__weighted_asl.yaml) | 5 | 7 | 61.0715 | 80.9937 | 41.1493 |
| 12 | 28389 | [`tiny_pad_mild_448__weighted_asl`](../../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__weighted_asl.yaml) | 5 | 7 | 61.0540 | 80.7350 | 41.3729 |
| 13 | 28389 | [`convnext_tiny_448_clahe_top3`](../../solutions/22_alternate_backbones_20261206/timm/configs/convnext_tiny_448_clahe_top3.yaml) | 5 | 7 | 61.0486 | 80.8914 | 41.2057 |
| 14 | 37523 | [`joint_448__bce_ranking`](../../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__bce_ranking.yaml) | 5 | 7 | 61.0314 | 81.2996 | 40.7631 |
| 15 | 37523 | [`joint_448__weighted_bce`](../../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__weighted_bce.yaml) | 4 | 6 | 61.0311 | 80.8299 | 41.2322 |
| 16 | 37523 | [`joint_448__asl_1_4`](../../solutions/24_loss_runs_20261206/loss_a/joint/configs/joint_448__asl_1_4.yaml) | 5 | 7 | 61.0161 | 81.0748 | 40.9575 |
| 17 | 37523 | [`focalnet_small_lrf_352_pad_top3`](../../solutions/22_alternate_backbones_20261206/timm/configs/focalnet_small_lrf_352_pad_top3.yaml) | 6 | 8 | 60.9762 | 80.8680 | 41.0844 |
| 18 | 28389 | [`joint_448__ral`](../../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__ral.yaml) | 5 | 7 | 60.9395 | 80.9901 | 40.8889 |
| 19 | 28389 | [`tiny_pad_mild_448__ral`](../../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__ral.yaml) | 6 | 8 | 60.8597 | 80.6792 | 41.0401 |
| 20 | 37523 | [`tiny_pad_mild_448__asl_1_4`](../../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__asl_1_4.yaml) | 6 | 8 | 60.6886 | 80.3221 | 41.0551 |
| 21 | 37523 | [`tiny_pad_mild_448__bce_ranking`](../../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__bce_ranking.yaml) | 5 | 7 | 60.6582 | 80.6387 | 40.6777 |
| 22 | 37523 | [`tiny_pad_mild_448__weighted_bce`](../../solutions/24_loss_runs_20261206/loss_a/tiny/configs/tiny_pad_mild_448__weighted_bce.yaml) | 5 | 7 | 60.5665 | 80.5450 | 40.5880 |
| 23 | 28389 | [`maxvit_tiny_448_pad_matched_top3`](../../solutions/22_alternate_backbones_20261206/maxvit/configs/maxvit_tiny_448_pad_matched_top3.yaml) | 5 | 7 | 60.3546 | 80.1503 | 40.5588 |
| 24 | 103 | [`vit_small__pad768_cross__asl_1_4`](../../solutions/24_loss_runs_20261206/vit/configs/vit_small__pad768_cross__asl_1_4.yaml) | 7 | 9 | 59.9917 | 79.8724 | 40.1109 |
| 25 | 28389 | [`joint_448__db`](../../solutions/24_loss_runs_20261206/loss_b/joint/configs/joint_448__db.yaml) | 5 | 7 | 59.8662 | 80.1392 | 39.5932 |
| 26 | 37523 | [`regnety_016_384_pad_top3`](../../solutions/22_alternate_backbones_20261206/timm/configs/regnety_016_384_pad_top3.yaml) | 4 | 6 | 59.7489 | 79.8872 | 39.6106 |
| 27 | 103 | [`vit_small__pad768_cross__ral`](../../solutions/24_loss_runs_20261206/vit/configs/vit_small__pad768_cross__ral.yaml) | 6 | 8 | 59.7489 | 79.7942 | 39.7035 |
| 28 | 28389 | [`tiny_pad_mild_448__db`](../../solutions/24_loss_runs_20261206/loss_b/tiny/configs/tiny_pad_mild_448__db.yaml) | 6 | 8 | 59.7275 | 79.9958 | 39.4593 |

## Train+Val 固定轮数

| 方案组 | 主机 | 方案 | 完成轮数 |
|---|---|---|---:|
| quad_fixed | 103 | [`02_pad768`](../../solutions/23_fixed_trainval_20261206/quad/pad768/original_configs/pad768.yaml) | 5 |
| quad_fixed | 28389 | [`matched_top3`](../../solutions/23_fixed_trainval_20261206/quad/matched_top3/original_configs/matched_top3.yaml) | 5 |
| quad_fixed | Windows | [`vit_small__pad448_mild_rrc`](../../solutions/23_fixed_trainval_20261206/quad/vit/original_configs/vit_small__pad448_mild_rrc.yaml) | 7 |
| quad_fixed | Windows | [`vit_small__pad768_cross__weighted_bce`](../../solutions/23_fixed_trainval_20261206/quad/vit/original_configs/vit_small__pad768_cross__weighted_bce.yaml) | 7 |
| triple_fixed | 103 | [`cross_view`](../../solutions/23_fixed_trainval_20261206/triple/cross_view/configs/cross_view.yaml) | 5 |
| triple_fixed | 103 | [`joint`](../../solutions/23_fixed_trainval_20261206/triple/joint/configs/joint.yaml) | 5 |
| triple_fixed | 103 | [`tiny_pad_cross`](../../solutions/23_fixed_trainval_20261206/triple/tiny_pad_cross/configs/tiny_pad_cross.yaml) | 5 |

[逐轮损失和验证指标](metrics.json) · [训练入口和数据准备](../../docs/training_20261206.md)
