# 2026-12-05 胸片训练进展

汇总时间 2026-12-05T19:53+08:00。官方 Val 共 1,559 个 study。主指标为前九类 Macro AUROC 与 Macro AP 的均值。

## 已完成实验

| 主机 | 方案 | 最佳轮 | Val 主指标 | AUROC-9 | AP-9 | 指标来源 |
|---|---|---:|---:|---:|---:|---|
| windows | `convnext_tiny__pad448_mild_rrc` | 5 | 60.8911 | — | — | 训练检查点备份 |
| windows | `convnext_tiny__pad448_random_clahe` | 5 | 60.8910 | — | — | 训练检查点备份 |
| 103 | `convnext_tiny__pad768_cross` | 5 | 60.2871 | 80.3172 | 40.2569 | 训练日志 |
| windows | `vit_small__pad448_mild_rrc` | 7 | 60.0127 | — | — | 训练检查点备份 |
| 103 | `vit_small__pad768_cross` | 6 | 59.8734 | 79.8012 | 39.9457 | 训练日志 |
| 103 | `vit_tiny__pad768_cross` | 8 | 59.2959 | 79.4054 | 39.1864 | 训练日志 |
| windows | `vit_tiny__clahe_pair448` | 6 | 58.9687 | — | — | 训练检查点备份 |
| windows | `vit_tiny__pad448_cross` | 8 | 58.9648 | — | — | 训练检查点备份 |
| 103 | `vit_tiny__pad768` | 7 | 58.9418 | 79.2315 | 38.6521 | 训练日志 |
| windows | `vit_tiny__pad448_mild_rrc` | 7 | 58.9021 | — | — | 训练检查点备份 |
| windows | `vit_tiny__pad448_random_clahe` | 8 | 58.7849 | — | — | 训练检查点备份 |
| cloud | `vit_base__pad448_cross` | 7 | 58.5841 | 78.9729 | 38.1953 | 训练日志 |
| cloud | `vit_base__pad448_random_clahe` | 8 | 58.5565 | 79.0314 | 38.0816 | 训练日志 |
| cloud | `vit_base__pad448_mild_rrc` | 8 | 58.4599 | 78.9122 | 38.0075 | 训练日志 |

Windows 原机 SSH 超时。已从 T4 上此前同步的 7 个已完成检查点读取训练期最佳主指标。JSON 的 `t4_validation` 单独记录对应权重在完整 Val 的复测。

## 进行中实验

| 主机 | 方案 | 已完成验证轮数 | 当前最佳轮 | 当前最佳 Val 主指标 |
|---|---|---:|---:|---:|
| 103 | `vit_small__pad768` | 3 | 3 | 57.9342 |
| 103 | `vit_small__pad768_cross__db` | 6 | 6 | 58.7521 |
| cloud | `vit_base__clahe_pair448` | 6 | 6 | 58.8922 |

103 的 ViT-Small 768 Cross 队列顺序为 DB → BCE＋Ranking → 加权 ASL → RAL → 普通 ASL（1/4）。

[逐轮指标和复测数据](metrics.json) · [训练方案及队列](../../solutions/20_pad_backbone_comparison/README.md)
