# 2026-12-05 胸片训练进展

汇总时间 2026-12-05T19:55+08:00。官方 Val 包含 1,559 个 study。主指标为前九类 Macro AUROC 与 Macro AP 的均值。
103、Windows 和云机的训练指标均读取自原机日志。

## 已完成实验

| 主机 | 方案 | 最佳轮 | Val 主指标 | AUROC-9 | AP-9 |
|---|---|---:|---:|---:|---:|
| windows | `convnext_tiny__pad448_mild_rrc` | 5 | 60.8911 | 80.9469 | 40.8353 |
| windows | `convnext_tiny__pad448_random_clahe` | 5 | 60.8910 | 80.8372 | 40.9447 |
| 103 | `convnext_tiny__pad768_cross` | 5 | 60.2871 | 80.3172 | 40.2569 |
| windows | `vit_small__pad448_mild_rrc` | 7 | 60.0127 | 79.8376 | 40.1879 |
| 103 | `vit_small__pad768_cross` | 6 | 59.8734 | 79.8012 | 39.9457 |
| 103 | `vit_tiny__pad768_cross` | 8 | 59.2959 | 79.4054 | 39.1864 |
| windows | `vit_tiny__clahe_pair448` | 6 | 58.9687 | 79.4683 | 38.4692 |
| windows | `vit_tiny__pad448_cross` | 8 | 58.9648 | 78.9948 | 38.9349 |
| 103 | `vit_tiny__pad768` | 7 | 58.9418 | 79.2315 | 38.6521 |
| windows | `vit_tiny__pad448_mild_rrc` | 7 | 58.9021 | 79.4033 | 38.4009 |
| windows | `vit_tiny__pad448_random_clahe` | 8 | 58.7849 | 79.1309 | 38.4390 |
| cloud | `vit_base__pad448_cross` | 7 | 58.5841 | 78.9729 | 38.1953 |
| cloud | `vit_base__pad448_random_clahe` | 8 | 58.5565 | 79.0314 | 38.0816 |
| cloud | `vit_base__pad448_mild_rrc` | 8 | 58.4599 | 78.9122 | 38.0075 |

## 已有中间结果的实验

| 主机 | 方案 | 已验证轮数 | 当前最佳轮 | 当前最佳 Val 主指标 |
|---|---|---:|---:|---:|
| 103 | `vit_small__pad768` | 3 | 3 | 57.9342 |
| 103 | `vit_small__pad768_cross__db` | 6 | 6 | 58.7521 |
| windows | `vit_small__pad448_random_clahe` | 2 | 2 | 56.3329 |
| windows | `vit_small__pad768_cross__asl` | 5 | 5 | 58.9907 |
| cloud | `vit_base__clahe_pair448` | 6 | 6 | 58.8922 |

103 的 ViT-Small 768 Cross 队列依次运行 DB、BCE＋Ranking、加权 ASL、RAL、普通 ASL（1/4）。

JSON 中的 `t4_validation` 是对应检查点在完整 Val 的独立复测。训练期逐轮指标记录在 `epochs`。

[完整指标](metrics.json) · [训练配置及队列](../../solutions/20_pad_backbone_comparison/README.md)
