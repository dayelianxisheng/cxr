# Full-image pad backbone comparison

CAFormer S36, MaxViT Tiny, Swin Small. Each uses attention pooling and a separate cross-view experiment. All inputs 448, max 4 views, ImageNet normalization, full pad BICUBIC. BCE, EMA 0.999, batch16, patience2, maximum10epochs. Windows serial queue waits for the entire Tiny queue to finish. Existing original-image audit is reused. Only official validation selects checkpoints.

## 2026-12-05 预处理与损失实验

[`queues/preprocess_combinations.py`](../../queues/preprocess_combinations.py) 为 ConvNeXt Base/Tiny 和 ViT Base/Small/Tiny 生成训练配置。各方案使用同一官方训练/验证划分，最多 4 图、有效 batch 16、EMA 0.999、最多 10 轮、早停耐心 2。

| 预处理方案 | 训练配置 |
|---|---|
| `pad768_cross` | 768 整图补边，跨视图交互 |
| `pad768` | 768 整图补边，注意力池化 |
| `pad448_cross` | 448 整图补边，跨视图交互 |
| `pad448_mild_rrc` | 448 整图补边，以 0.5 概率使用 scale 0.90–1.00 的方形 RRC |
| `pad448_random_clahe` | 448 整图补边，以 0.3 概率使用轻量 CLAHE |
| `clahe_pair448` | 448 原图与 CLAHE 双表示 |

ViT-Small 768 Cross 的损失实验通过重复传入 `--loss-trial` 串行运行。103 先跑 `db` 和 `bce_ranking`，随后用 `vit_small_loss_103.sh --append` 跑 `weighted_asl`、`ral` 和 `asl_1_4`。Windows 队列比较 `asl` 和 `weighted_bce`，由 PyCharm 终端启动。两组 ASL 配置的正样本 gamma 分别为 0 和 1。

`weighted_asl` 采用 CheXFusion 式训练集阳性率加权，`asl_1_4` 采用相同的 gamma 和 clip 做无类别权重对照。RAL 使用作者公开的多标签参数，按标签取均值以匹配本训练器的损失归约。[CheXFusion 论文](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/html/Kim_CheXFusion_Effective_Fusion_of_Multi-View_Features_Using_Transformers_for_Long-Tailed_ICCVW_2023_paper.html) · [RAL 作者实现](https://github.com/WongiPark0628/RAL)

[训练指标和实验状态](../../results/training_20261205/README.md)
