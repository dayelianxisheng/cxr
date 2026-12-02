# CXR 外部测试集模型融合结果

- 样本：1414 studies
- 有效且去重后的预测模型：33
- 优化指标：official_primary

## 最佳单模型

- legacy_02_cxr_7781_ort_trtep_nocache_20261113_submission_ort_nocache_t4.csv
- Macro AUC-10：77.3547%
- Macro AUC-9：77.0527%
- 官方主指标代理：59.0009%

## 最佳两模型组合

- 01_convnext_baseline__base_448_rrc4__base_448_rrc4: 权重 0.6200
- legacy_13_cxr_focal29_cswin28_pvt43_cost_20261112_submission.csv: 权重 0.3800
- Macro AUC-10：77.7779%
- Macro AUC-9：77.5610%
- 官方主指标代理：59.7015%

## 最佳三模型组合

- 01_convnext_baseline__base_448_rrc4__base_448_rrc4: 权重 0.4900
- 11_regnet__regnety_8gf__regnety_8gf: 权重 0.2100
- legacy_01_cxr_7770_verify_20261112_submission.csv: 权重 0.3000
- Macro AUC-10：78.1197%
- Macro AUC-9：77.8931%
- 官方主指标代理：59.9606%

## 最佳四模型组合

- 01_convnext_baseline__base_448_rrc4__base_448_rrc4: 权重 0.3920
- 11_regnet__regnety_8gf__regnety_8gf: 权重 0.1680
- legacy_01_cxr_7770_verify_20261112_submission.csv: 权重 0.2400
- legacy_13_cxr_focal29_cswin28_pvt43_cost_20261112_submission.csv: 权重 0.2000
- Macro AUC-10：78.2021%
- Macro AUC-9：77.9641%
- 官方主指标代理：60.0850%

## 跨折稳定高权重模型

- 01_convnext_baseline__base_448_rrc4__base_448_rrc4: CV平均权重 0.3811, 入选率 100.0%, 全test权重 0.3750
- legacy_01_cxr_7770_verify_20261112_submission.csv: CV平均权重 0.1353, 入选率 100.0%, 全test权重 0.1250
- 11_regnet__regnety_8gf__regnety_8gf: CV平均权重 0.1186, 入选率 100.0%, 全test权重 0.1250
- legacy_13_cxr_focal29_cswin28_pvt43_cost_20261112_submission.csv: CV平均权重 0.1087, 入选率 90.0%, 全test权重 0.1250
- 09_maxvit__tiny_384__tiny_384: CV平均权重 0.0656, 入选率 80.0%, 全test权重 0.0833
- 12_nfnet__nfnet_f0__nfnet_f0: CV平均权重 0.0390, 入选率 60.0%, 全test权重 0.0417
- 01_convnext_baseline__base__base: CV平均权重 0.0376, 入选率 50.0%, 全test权重 0.0417
- legacy_02_cxr_7781_ort_trtep_nocache_20261113_submission_ort_nocache_t4.csv: CV平均权重 0.0231, 入选率 50.0%, 全test权重 0.0417
- legacy_09_cxr_7781_current_docker_20261113_submission.csv: CV平均权重 0.0206, 入选率 50.0%, 全test权重 0.0417
- legacy_10_cxr_7781_direct_trt_docker_20261113_submission.csv: CV平均权重 0.0202, 入选率 30.0%, 全test权重 0.0000
- legacy_03_cxr_final_7781_20261113_submission.csv: CV平均权重 0.0143, 入选率 30.0%, 全test权重 0.0000
- legacy_05_cxr-subgroup-kd-20261111_d3_epoch4_submission_submission_four_plus_distill_classwise.csv: CV平均权重 0.0139, 入选率 30.0%, 全test权重 0.0000
- 06_efficientnet__b0__b0: CV平均权重 0.0043, 入选率 10.0%, 全test权重 0.0000
- legacy_06_cxr-subgroup-kd-20261111_replace_nf_with_d3_four_20261112_submission.csv: CV平均权重 0.0037, 入选率 10.0%, 全test权重 0.0000
- 01_convnext_baseline__tiny__tiny: CV平均权重 0.0034, 入选率 10.0%, 全test权重 0.0000

## 文件说明

- single_models.csv：全部单模型排名
- best_pairs.csv：全部两模型组合的最佳比例
- best_triples.csv：三模型候选及比例
- best_quads.csv：四模型候选及比例
- weight_stability.csv：跨折权重与入选稳定性
- cv_folds.csv：重复交叉校验结果
- report.json：机器可读总报告
