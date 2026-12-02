# MIMIC-CXR 公开方案：预处理以外的可借鉴内容

本调研只提取直接在 MIMIC-CXR / MIMIC-CXR-LT 上验证过的方法。排序以验证效果证据为主，暂不按推理延迟筛选。比赛实施时仅使用赛方训练数据和 ImageNet 等合规通用预训练权重。

## 结论与优先级

1. 完整复现 CheXFusion 的空间 token 级多视图融合与 ML-Decoder。
2. 在固定的 448/RRC 输入上严格比较 Linear、CSRA、ML-Decoder。
3. 重新比较 BCE、ASL、加权 ASL 和 DB；当前 DB 不能未经消融继续作为默认损失。
4. 比较 AdamW 与 Lion。
5. 建立单图模型加同 study 视图加权平均的强基线。
6. 前五项稳定后再训练 Head/Tail/All 专家和内部自蒸馏。

## 1. 完整 CheXFusion，而不是全局特征 Lite 版

公开冠军采用两阶段训练：

1. 用全部视图训练单图 ConvNeXt + ML-Decoder；
2. 冻结 backbone，将每张图的二维空间特征图投影为 `16×16×768` token；
3. 一个 study 最多 4 张图，加入二维位置编码和每张图的 segment embedding；
4. 将全部视图 token 输入 Transformer Encoder；
5. 用每个类别独立的 class query 通过 ML-Decoder 解码。

验证消融：

| 方法 | 总 mAP | 总 AUC | Tail mAP |
|---|---:|---:|---:|
| 单视图 | 0.340 | 0.833 | 0.152 |
| 视图概率加权平均 7:3 | 0.362 | 0.847 | 0.167 |
| 特征拼接 | 0.357 | 0.839 | 0.173 |
| **CheXFusion** | **0.372** | **0.847** | **0.188** |

这说明多视图本身带来主要收益，空间 token 融合在加权平均之上又增加 0.010 mAP，Tail 类提升更明显。

当前仓库的 `chexfusion_lite` 只对每张图已经全局池化后的一个向量做 Transformer 和 cross-attention，使用 384 输入、最多 3 图。它适合快速验证，但不是上述完整结构。应新增完整版本，保留空间特征图并支持 4 图。

来源：[CheXFusion 论文](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Kim_CheXFusion_Effective_Fusion_of_Multi-View_Features_Using_Transformers_for_Long-Tailed_ICCVW_2023_paper.pdf)、[官方代码](https://github.com/dongkyunk/CheXFusion)

## 2. 类别专属分类头：CSRA 和 ML-Decoder

胸片多标签的病灶区域不同，单一 GAP 向量会把不同类别所需的空间信息压在一起。公开方案主要采用两类 head：

- **CSRA**：每个类别在空间特征图上形成自己的响应，再组合全局残差和类别关注区域；
- **ML-Decoder**：每个类别使用 class query，从空间 token 中读取与该类别相关的证据，同时建模标签关系。

同一 CXR-LT 论文中，ConvNeXt-Base + Linear 为 0.3025 mAP，ConvNeXt-Base + CSRA 为 0.3198，增加 0.0173；ConvNeXt-Large + CSRA 反而只有 0.3065，说明更大 backbone 并不自动更好。

仓库已有 `spatial_csra`，但当前是 384 + ASL。论文证据对应 448 + BCE，因此必须按论文组合跑一次，再拆分 head 与 loss 的贡献。ML-Decoder 需要单独增加完整实现。

来源：[CSRA/架构消融论文](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Jeong_An_Optimized_Ensemble_Framework_for_Multi-Label_Classification_on_Long-Tailed_Chest_ICCVW_2023_paper.pdf)、[LTCXNet](https://arxiv.org/abs/2411.10746)

## 3. 损失函数：先重新建立 BCE 基线

公开结果存在冲突，不能仅因“长尾”就默认复杂 loss 更好：

| Loss | 验证 mAP |
|---|---:|
| **BCE** | **0.3198** |
| Weighted BCE | 0.2661 |
| DB | 0.2875 |
| Label smoothing | 0.3031 |
| Focal | 0.3014 |

另一条冠军路线使用加权 ASL，同时处理类别间频率差异和每类正负样本不平衡。其默认 ASL 参数为 `gamma_pos=1`、`gamma_neg=4`、`clip=0.05`，类别权重来自训练集阳性率。

因此建议固定同一个 ConvNeXt-Base + 448/RRC + 同一 head，只比较：

1. BCE；
2. 当前 ASL；
3. CheXFusion 公式的训练集频率加权 ASL；
4. 当前 DB。

仓库 `15_loss_comparison` 已有 BCE、ASL、DB，但需要在新的固定输入和 head 上重跑，并补充精确的加权 ASL。所有频率只能从对应训练折计算。

来源：[BCE/DB/Focal 消融](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Jeong_An_Optimized_Ensemble_Framework_for_Multi-Label_Classification_on_Long-Tailed_Chest_ICCVW_2023_paper.pdf)、[加权 ASL 公式](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Kim_CheXFusion_Effective_Fusion_of_Multi-View_Features_Using_Transformers_for_Long-Tailed_ICCVW_2023_paper.pdf)

## 4. Lion 优化器

公开实验中，AdamW 的 development mAP 为 0.3093；Lion 多组参数为 0.3322–0.3419，作者最终选用 `lr=4e-5, beta=(0.9,0.99)`。该结果与学习率一起变化，不足以单独证明优化器贡献，但幅度足够大，值得作为严格受控实验。

建议在最佳 preprocessing + head + loss 固定后，仅切换：

- AdamW：当前设置；
- Lion：`lr=4e-5, betas=(0.9,0.99)`；
- 两者使用相同 warmup、scheduler、epoch 和 early stopping。

来源：[优化器消融](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Jeong_An_Optimized_Ensemble_Framework_for_Multi-Label_Classification_on_Long-Tailed_Chest_ICCVW_2023_paper.pdf)

## 5. 视图策略：先建立简单而强的基线

CheXFusion 的单图模型在 study 内做视图概率加权平均，已经从 0.340 提升到 0.362 mAP。其验证结果表明 frontal 权重越高通常越好，最佳报告配置为 frontal:lateral = 7:3。

我们应同时保留三条对照：

1. 每张图独立预测，study 内简单平均；
2. 仅在验证集确定 frontal/lateral 权重；
3. 学习式 attention/CheXFusion。

这样能判断复杂融合是否真的超过简单平均。视图权重属于超参数，只能在训练折对应验证集确定，测试时固定。

来源：[多视图消融](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Kim_CheXFusion_Effective_Fusion_of_Multi-View_Features_Using_Transformers_for_Long-Tailed_Chest_ICCVW_2023_paper.pdf)

## 6. Head/Tail/All 专家：有效但收益较小

将类别拆成 Head、Tail 并直接拼接预测反而比 All 模型差：0.3332 对 0.3419 mAP；将 All、Head、Tail 三者平均才提高到 0.3426。原因是只训练 Head/Tail 会破坏跨组标签共现关系。

因此专家模型只能作为后期融合：

- All 模型必须保留；
- 专家模型与 All 对重叠类别平均；
- Head/Tail 分组和融合权重只用验证集确定；
- 预期收益较小，优先级低于多视图和分类 head。

来源：[Head/Tail/All 消融](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Jeong_An_Optimized_Ensemble_Framework_for_Multi-Label_Classification_on_Long-Tailed_Chest_ICCVW_2023_paper.pdf)

## 7. 合规的内部自训练与自蒸馏

CheXFusion 使用 Noisy Student 和三轮软伪标签，但原方案引入 CheXpert、NIH、VinDr-CXR，不能按本赛规则复现。可以保留算法思想，数据严格限制在赛方训练集：

- 每折 teacher 只能由该折训练子集训练；
- 对该折训练子集生成 soft logits，或使用历史 checkpoint/EMA teacher；
- student 使用更强增强、stochastic depth 和 soft target；
- 不能对该子模型的验证样本或测试样本生成训练用伪标签。

仓库 `14_self_distillation` 已具备合规方向。它排在主结构和 loss 确定之后，因为 teacher 质量决定上限。

## 8. ADNet 高分辨率解码头

ADNet 从 ConvNeXt 的多层高分辨率特征逐级解码，并用轻量 attention 和 harmonic magnitude pooling 保留小病灶信息。公开 MIMIC-CXR 结果中，ImageNet-1K ConvNeXt-T、416 输入报告 AUROC 85.3。该方法不依赖医学预训练时仍可使用。

仓库已有 `03_convnext_adnet`，应在 416/448 输入上与相同 ConvNeXt-T 普通 head 做严格对照。它与 CSRA/ML-Decoder解决的问题不同：ADNet侧重恢复高分辨率局部特征，后两者侧重类别专属读出。

来源：[ADNet 官方代码与结果](https://github.com/MMAI-Laboratory/ADNet)

## 建议实际顺序

### 第一阶段：确定单模型主体

1. ConvNeXt-Base 448/RRC + Linear + BCE；
2. 同配置改为 Spatial-CSRA；
3. 同配置改为 ML-Decoder；
4. 在最佳 head 上比较 BCE、ASL、加权 ASL、DB；
5. 在最佳组合上比较 AdamW 与 Lion。

### 第二阶段：确定 study 融合

1. 单图概率平均；
2. frontal/lateral 固定加权；
3. 当前 attention pooling；
4. CheXFusion Lite；
5. 完整空间 token CheXFusion。

### 第三阶段：提高上限

1. 分辨率 512/768/1024；
2. ADNet；
3. Head/Tail/All 专家；
4. 合规自蒸馏；
5. 不同 backbone/折/随机种子的验证集定权融合。

评价时同时报告比赛主指标、逐类 AUC/AP、Head/Medium/Tail 分组结果和单视图/多视图子集结果。公开 CXR-LT 多数论文以 mAP 为主，而我们的最终选择必须以本比赛官方指标为准。
