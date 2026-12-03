# ConvNeXt实验结果快照

采集时间：2026-12-03T14:26:19+08:00。

已完成20项；另存运行中实验的已完成epoch，非最终成绩。新增8项预处理仍排队，暂无结果。

主指标 = (Macro AUC-9 + Macro AP-9) / 2。CSV保留0–1数值，下表为百分数。交叉验证折的验证集不同，不与1559-study官方验证集直接排名比较。

|实验|主机|状态|最佳轮|Primary|AUC-9|AP-9|验证范围|
|---|---|---|---:|---:|---:|---:|---|
|01_pad_full|103|completed|4|60.9349|80.8527|41.0172|official_validation_1559|
|13_cross_view|103|completed|5|60.7550|80.7232|40.7869|official_validation_1559|
|02_pad_mild|103|completed|4|60.6257|80.6828|40.5687|official_validation_1559|
|19_convnextv2|103|completed|5|60.6021|80.4727|40.7316|official_validation_1559|
|17_head_rebalance|103|completed|1|60.5661|80.5655|40.5668|official_validation_1559|
|00_control|103|completed|4|60.5407|80.5200|40.5614|official_validation_1559|
|22_cv_fold0|103|completed|4|60.5053|81.0153|39.9953|patient_cv_fold|
|07_frontal_aux|windows|completed|4|60.3988|80.3831|40.4144|official_validation_1559|
|04_small_erasing|windows|completed|5|60.3198|80.1053|40.5343|official_validation_1559|
|11_class_view|103|completed|4|60.3136|80.3182|40.3089|official_validation_1559|
|09_single_dual|windows|completed|4|60.3002|80.1139|40.4865|official_validation_1559|
|08_frontal_aux_drop|windows|completed|4|60.2070|80.1000|40.3141|official_validation_1559|
|05_study_mixup|windows|completed|4|60.1266|80.1603|40.0930|official_validation_1559|
|06_view_dropout|windows|completed|4|60.0767|80.1237|40.0296|official_validation_1559|
|03_strong_intensity|windows|completed|4|60.0461|80.1865|39.9057|official_validation_1559|
|12_label_query|103|completed|5|59.9295|79.4023|40.4567|official_validation_1559|
|18_imagenet1k|103|completed|5|59.8228|79.9747|39.6709|official_validation_1559|
|14_chexfusion_lite|103|completed|5|59.5263|79.6571|39.3955|official_validation_1559|
|20_regional_only|103|completed|5|58.8715|79.6325|38.1105|official_validation_1559|
|21_added_only|103|completed|6|57.4651|78.2718|36.6583|official_validation_1559|

## 已有本地映射test评估

此处为既有映射标签的本地评估，不是官方提交成绩；与验证指标分开记录。保存结果不代表以此选择后续训练方案。

|评估目录|Study数|Primary|AUC-9|AP-9|
|---|---:|---:|---:|---:|
|eval_cross_view_mapped_test|1414|59.4609|77.0795|41.8422|
|eval_pad_full_mapped_test|1414|59.5088|77.5962|41.4214|
|eval_pad_full_mapped_test_tta|1414|59.5634|77.6863|41.4405|
|eval_pad_full_mapped_test_tta3|1414|59.3826|77.4418|41.3233|

目录保留每轮metrics.csv、逐类/子组class_metrics.jsonl及完成标记；映射评估保留权重/清单哈希与精度、TTA信息。未上传图像、逐样本标签、预测或模型权重。

用户反馈的历史四模型官方提交成绩为60.23，不属于本批单模型验证成绩。
