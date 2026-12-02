# 严格独立模型全量融合搜索（2026-12-02）

- 数据：1414个映射study
- 候选：18个独立训练checkpoint
- 排除：全部 `legacy_*` 历史提交和内部多模型融合预测
- 二模型：全部153组，正权重0.01网格
- 三模型：全部816组经过0.1网格，前300组再以0.01坐标网格细化
- 四模型：全部3060组经过0.1网格，前500组再以0.01坐标网格细化

## 最佳二模型

- ConvNeXt Base 448 RRC4：0.700
- MaxViT Tiny 384：0.300

- Official Primary：0.594934
- Macro AUC-10：0.775752
- Macro AUC-9：0.773034
- Macro AP-9：0.416834

## 最佳三模型

- ConvNeXt Base 448 RRC4：0.630
- MaxViT Tiny 384：0.180
- RegNetY-8GF：0.190

- Official Primary：0.597121
- Macro AUC-10：0.778566
- Macro AUC-9：0.776151
- Macro AP-9：0.418091

## 最佳四模型

- ConvNeXt Base 448 RRC4：0.590
- MaxViT Tiny 384：0.130
- RegNetY-8GF：0.150
- NFNet-F0：0.130

- Official Primary：0.598271
- Macro AUC-10：0.779409
- Macro AUC-9：0.776974
- Macro AP-9：0.419569

## 文件

- `all_2_model_combinations.csv`：153组完整排行
- `all_3_model_combinations.csv`：816组完整排行
- `all_4_model_combinations.csv`：3060组完整排行
- `report.json`：最佳结果和搜索口径
- `atomic_exhaustive_20261202.log`：完整运行日志
