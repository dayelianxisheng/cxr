# ConvNeXt 训练方法独立对照

基线：ConvNeXt Base / 448 / 每study最多4图 / ImageNet-22K→1K / attention pooling / BCE。
除明确列出的实验变量外，batch=16、最多10 epoch、patience=2、AdamW、warmup 1 epoch、cosine、EMA 0.999、BF16一致。
只用官方开发集；每个子模型的训练与验证患者隔离。所有模型从公开自然图像权重全量训练；17号是明确登记的第二阶段分类头训练。

## 独立实验表

|编号|变化|目的|
|---|---|---|
|00|重跑原始BCE控制组|确认独立方案代码与基线一致|
|01|保持比例补边，保留基线仿射|仅改变RRC为完整视野补边，比较预处理|
|02|保持比例补边，轻度仿射|相对01仅改变几何增强强度|
|03|强度增强：gamma p=.5 范围.8–1.2、亮度.1、对比度.15、自动对比度/模糊/噪声各p=.1|成像风格变化|
|04|小面积RandomErasing，p=.25，面积1%–5%|局部遮挡鲁棒性|
|05|study级MixUp，alpha=.2|仅相同有序视图布局配对，所有图与标签共享混合系数|
|06|辅助视图丢弃p=.3，保留正位|降低对侧位的依赖|
|07|正位单图BCE辅助监督，权重.1|加强AP/PA图像自身表征；不强迫侧位承载全部study标签|
|08|07+06|预先登记的组合，比较相对各单项的增益|
|09|单图双增强+同视图概率一致性，权重.1|单图稳定特征|
|10|仅AP-only应用强度增强|视图域增强|
|11|每类别独立视图注意力|疾病特异的视图选择|
|12|空间token的标签查询decoder，维度256|ML-Decoder启发的本地适配，不宣称论文完整复现|
|13|视图Transformer+残差门控|保留视图embedding，学习跨视图交互|
|14|ChexFusion-Lite|本地轻量实现；不是官方CheXFusion完整复现|
|15|患者均衡采样|每个患者的总抽样权重相同|
|16|来源均衡采样，上限3倍|官方新增数据与原数据的权重对照|
|17|从00的best开始，只训练分类头，平方根重采样上限2倍|阶段式解耦；最多3轮、patience=2，原验证样本始终不参与更新|
|18|ConvNeXt Base ImageNet-1K权重|预训练来源对照；上游原始分辨率也有差异，不作纯数据量因果结论|
|19|ConvNeXtV2 Base FCMAE ImageNet权重|架构和预训练方法联合变化，不作单因素权重结论|
|20|仅原区域赛训练来源|数据来源消融，训练量同时变化|
|21|仅国赛新增训练来源|数据来源消融，训练量同时变化|
|22 fold0/1/2|全部官方开发集，3折patient-grouped CV|每个子模型从通用权重独立开始；绝不继承跨折训练权重|
|23|BCE正例权重sqrt(negative/positive)，截断1–4|温和损失重加权，统计仅来自该模型训练集|
|24|平方根逆频率采样，最高2倍|温和长尾重采样|
|25|ASL gamma-=4、gamma+=1、clip=.05|降低简单负例的主导效应|

28个运行（22号含3折）。先报告单项，组合仅08号；不会自动按测试数据选择配置或生成融合比例。

## 数据门禁

`prepare.py`校验每个图像的实际读取、二值标签、study标签一致性、患者/图像/study隔离、文件SHA256与解码像素SHA256。
跨训练/验证的精确内容重复会直接阻止启动。dHash同值只产生人工复核候选，不自动认定相同，不自动删除。
CV按患者分组；如果精确相同图像对应多个患者ID，将患者关联成一个组后划分，以避免跨折内容重复。
每个fold输出标签支持数，所有参与指标的类别必须同时有正负样本。

## 指标与解释

- 主指标：0.5 Macro-AUC-9 + 0.5 Macro-AP-9，AP使用average_precision_score。
- 独立记录逐类AUC/AP、固定0.5阈值support-weighted F1及AP-only、单图、多图等子组。
- AP依赖阳性率；不同来源/折的绝对AP不能直接解释为模型能力变化。
- 总分与类别/子组指标一起报告；只有对应验证集参与早停、checkpoint和超参选择。
- 本轮只有seed42，结果是初步实验对照，不声称已经消除训练随机性。

## DB Loss核查

继承实现对原始logits施加训练集先验偏置、负类2倍缩放、分布重加权与focal调制，再调用BCEWithLogits。
模型头返回logits；验证阶段仅做一次sigmoid，没有发现重复sigmoid。
这种目标不保证输出概率校准，不能将其平均预测偏移直接认定为bug。
`tests/test_methods.py`检查其数值/梯度、MixUp布局与标签一致性、辅助监督屏蔽、采样权重以及attention padding隔离。
保留历史DB实现，不根据测试分数改写公式，也不把数值对照说成官方论文完整复现验证。

## 来源与权重

- ImageNet Base: https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384 (Apache-2.0)
- ImageNet-1K Base: https://huggingface.co/timm/convnext_base.fb_in1k (Apache-2.0)
- FCMAE Base: https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384 (CC-BY-NC-4.0；仅赛事评审，不公开分发权重)
- 多视图/标签查询参考： https://github.com/dongkyunk/CheXFusion

`cache_weights.py`检查公开可下载状态、许可证、固定revision，记录配置、权重、模型卡SHA256。下载后的正式训练离线读取缓存。

## 在103运行

在仓库根目录配置`server/.env`，准备数据审计目录后运行：

```bash
bash queues/convnext_methods_20261203.sh
```

队列持有flock，严格串行，每项先用真实训练数据中图像最多的study做前向/反向/优化器更新检查。
PyTorch分配预算20GiB，额外保留1GiB给CUDA上下文，项目上限21GiB。
仅OOM时物理batch减半、梯度累积倍增，保持有效batch16；其他错误直接停止并保留日志。
已完成项跳过，存在last.pt的兼容运行恢复；烟雾检查输出到独立目录，不产生可复用训练checkpoint。

### Windows / 103 split (2026-12-03)

`queues/convnext_methods_hosts.json` assigns 13 independent augmentation and
imbalance experiments to Windows. The remaining 15 stay on 103. Both hosts run
serially; 103 retains the control/head-rebalance dependency and all CV folds.
Windows uses its existing `cxr` Python environment and an isolated checkout.
Original image bytes and labels are preserved. Remapped manifest paths point to
`E:/data/datasets/cxr_methods_20261203`; all 46,013 files are checked against the
103 SHA-256 audit and decoded before training. Code, weight cache, and training output also go to E:.

Start the Windows queue with `queues/start_convnext_methods_windows.ps1`.
It creates a current-user, limited-privilege scheduled task running
`queues/convnext_methods_windows.ps1`; no open SSH/IDE window is needed after
transfer. The queue waits for both data-transfer and pinned-weight markers,
checks actual inputs, then smoke-tests each exact experiment before training.
Batch starts at 16; only a measured CUDA OOM enables smaller microbatches with
effective batch 16. On the 16 GB GPU, the allocator budget is 12 GiB (13 GiB
project budget including CUDA context), leaving room for Windows desktop use.
The 103 setting remains 21 GiB. Workers=4 on Windows, seed/split/optimizer and
other scientific settings unchanged. Canonical UTF-8 log: 
`E:/data/outputs/cxr-methods-20261203/queue.log`.

Transfer markers alone do not prove training has started. Check the first
nonzero formal batch and GPU activity. Failed runs stop the queue; checkpoints
are resumed only after the trainer validates configuration compatibility.
