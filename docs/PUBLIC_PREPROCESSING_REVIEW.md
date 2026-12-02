# MIMIC-CXR-JPG 公开方案的数据预处理调研

本文只整理直接使用 MIMIC-CXR-JPG / MIMIC-CXR-LT 的公开论文和官方代码，重点关注图像输入、增强、多视图和标签预处理。所有拟议实验只使用赛方训练集；医学预训练、外部数据训练和利用测试集调参均不纳入实施方案。

## 结论

当前最有证据支持的改动是把主实验从 `384 + crop-black-border + pad` 改为 `448 + RandomResizedCrop`，并把一个 study 的图像上限从 3 张提高到 4 张。随后完整比较 512、768 和 1024，先按验证效果确定最优输入，不在探索阶段用推理延迟淘汰方案。训练集灰度统计归一化作为独立消融。

公开研究没有支持必须先裁掉黑边。相反，公开强方案主要使用直接缩放、RandomResizedCrop 或多分辨率训练。因此，黑边裁剪应作为独立消融项，而不是默认预处理。

## 公开方案

### 1. CXR-LT 第三名：ConvNeXt-Base 的输入消融

论文在同一 MIMIC-CXR-LT 任务上比较了直接 Resize 和 RandomResizedCrop：

| 输入 | 验证 mAP |
|---|---:|
| Resize 224 | 0.2984 |
| RandomResizedCrop 224 | 0.3400 |
| Resize 448 | 0.3198 |
| **RandomResizedCrop 448** | **0.3454** |
| Resize 640 | 0.3053 |
| RandomResizedCrop 640 | 0.3307 |

训练使用水平翻转、RandomResizedCrop，并消融旋转和 Gamma 校正；推理阶段用中心裁剪。完整的 `flip + RRC + rotation + gamma` 得到 0.3485 development mAP，而只用 `flip + RRC` 得到 0.3459。由此可见，主要收益来自 RRC；旋转和 Gamma 只能作为小幅增益实验。

来源：[论文 PDF](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Jeong_An_Optimized_Ensemble_Framework_for_Multi-Label_Classification_on_Long-Tailed_Chest_ICCVW_2023_paper.pdf)

### 2. CXR-LT 冠军 CheXFusion：高分辨率、四视图和强增强

官方代码的输入配置为 1024。每张 JPG 先用 Lanczos4 直接缩放到 1024×1024，再执行：

- RandomResizedCrop，`scale=(0.9, 1.0)`；
- 水平翻转，概率 0.5；
- ShiftScaleRotate，概率 0.5；
- RandomBrightnessContrast，概率 0.5；
- Optical/Grid/Elastic distortion 三选一，整体概率 0.2；
- Gaussian noise / Gaussian blur / Motion blur / Median blur 四选一，整体概率 0.2；
- ImageNet 形式归一化。

验证只做 Lanczos4 Resize 和归一化。数据按 `study_id` 分组，一个 study 最多随机取 4 张图，不足 4 张补零。该方案说明多视图和较高分辨率有价值，但其中的 Elastic/Grid/Optical distortion 可能改变胸片形态，应在温和方案稳定后单独测试。

来源：[官方代码](https://github.com/dongkyunk/CheXFusion)、[论文](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Kim_CheXFusion_Effective_Fusion_of_Multi-View_Features_Using_Transformers_for_Long-Tailed_ICCVW_2023_paper.pdf)

### 3. CXR-LT 增强方案：512/768、Mosaic、Mixup 和 CutMix

公开方案使用 EfficientNetV2-S 和 ConvNeXt，输入为 224、512 或 768，并缩放到 `[0, 1]`。EfficientNetV2-S 从 224 提高到 512 后 development mAP 从 0.300 提高到 0.322；768 为 0.324，边际收益明显变小。

其常规增强包括随机缩放、水平翻转、旋转、对比度、饱和度和亮度；还测试 CutOut、Mixup、CutMix 和 Mosaic。Mosaic 将四张训练图拼接，标签采用四个多标签向量的并集，即求和后裁剪到 `[0, 1]`，而不是平均标签。

Mosaic 会制造非真实的胸片布局，且我们的任务是 study 级多视图分类，因此只列为后期低优先级实验，不应与基础预处理同时改动。

来源：[论文 PDF](https://openaccess.thecvf.com/content/ICCV2023W/CVAMD/papers/Nguyen-Mau_Advanced_Augmentation_and_Ensemble_Approaches_for_Classifying_Long-Tailed_Multi-Label_Chest_ICCVW_2023_paper.pdf)

### 4. MIMIC-CXR 分辨率研究：单一最佳分辨率并不存在

该研究比较 256、512、1024 和 2048，并发现不同标签偏好的尺度不同；1024 经常较强，但 2048 并不稳定优于 1024，多尺度集成效果更好。官方实现使用单通道训练集统计 `mean=0.449, std=0.226`，常规训练增强为水平翻转和约 ±15° 旋转。

这支持两个实验方向：比较 ImageNet 归一化与仅由训练集计算的灰度均值/标准差；完整比较 448、512、768 和 1024，观察不同标签的分辨率收益，而不是假定单一分辨率对全部类别最优。

来源：[论文全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10403240/)、[官方代码](https://github.com/jacobhinkle/cxr_classification)

### 5. LongTailCXR 官方基线：简单但可作为下界

官方代码直接将图像缩放到 256×256，训练只用水平翻转、±15° 旋转和 ImageNet 归一化。它适合验证数据管线，但不是当前值得重点投入的高性能方案。

来源：[官方代码](https://github.com/VITA-Group/LongTailCXR)

## 与当前代码的差异

当前 `01_convnext_baseline` 使用：

- 384×384；
- 近黑边裁剪后补成正方形；
- ImageNet 归一化；
- 水平翻转 0.5；
- ±5°、2% 平移、0.95–1.05 缩放；
- 一个 study 最多 3 张图。

公开强方案给出的主要差异是：448/512 及更高分辨率、RRC、最多 4 张图，以及更丰富但风险更高的像素增强。黑边裁剪没有直接的公开消融支撑。

## 建议实验队列

所有实验固定原有划分、模型、损失、优化器和随机种子，只改变指定预处理变量，按验证集指标选择，禁止查看测试集结果后修改。

1. **P1：ConvNeXt-Base 448 RRC**  
   `RandomResizedCrop(448, scale=(0.9,1.0)) + HFlip(0.5) + 轻度 affine`；验证使用确定性 Resize/CenterCrop；最多 4 张 study 图像。
2. **P2：高分辨率阶梯实验**  
   保持 P1 其余设置不变，依次训练 512、768、1024。先按同一验证集上的总体指标、逐类 AUC/AP 和长尾类表现排序；记录推理时间但不用于当前淘汰。
3. **P3：三种几何预处理严格消融**  
   在 448 下比较当前 crop-black-border+pad、直接 stretch resize、RRC；其余完全一致。
4. **P4：归一化消融**  
   ImageNet normalization 与仅由训练集统计得到的单通道 mean/std 对比。不能读取验证/测试图像统计量。
5. **P5：温和强增强**  
   在 P1 上加入 brightness/contrast、Gamma、轻度 blur/noise。先不使用 Elastic/Grid/Optical distortion。
6. **P6：CheXFusion 强增强复现**  
   只有 P5 证明强度增强有效后再测试；与 P1 独立对照。
7. **P7：Mosaic 标签并集**  
   低优先级，只在长尾类别 mAP 仍明显不足时测试，并重点检查对整体 AUC 和常见类的副作用。

## 实施约束

- 预训练权重只使用 ImageNet 等通用数据，不能使用论文中的 NIH、CheXpert、MIMIC 医学预训练权重。
- 所有归一化统计、标签先验和采样参数只从对应训练折计算。
- 验证和测试阶段关闭随机增强；BN 使用 eval 模式。
- 当前探索阶段先按验证效果选择输入和增强，推理时间只记录，不作为淘汰条件。效果确认后再单独通过蒸馏、较小 backbone、TensorRT、FP16/INT8、算子融合或减少输入视图等方式优化到 100 ms/study。
- 比赛数据已经提供二值标签时，不重新套用 MIMIC 的 `U-Zero/U-One/U-Ignore` 不确定标签策略。

## 数据集依据

MIMIC-CXR-JPG 官方页面说明其由 MIMIC-CXR DICOM 转换而来，包含 377,110 张 JPG 和 227,827 份报告对应的结构化标签，并提供标准划分和元数据：[PhysioNet 官方页面](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)。CXR-LT 是在该数据上扩展出的公开长尾多标签任务：[挑战赛总结论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11365790/)。
