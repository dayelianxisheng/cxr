# ConvNeXt strong augmentation

当前强增强、ASL 与 AP ranking 方案。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `small_asl_aprank`: `convnext_small.fb_in22k_ft_in1k_384`
- `base_asl_aprank`: `convnext_base.fb_in22k_ft_in1k_384`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/small_asl_aprank.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
