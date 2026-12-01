# Loss comparison

固定 ConvNeXt-Small 和数据增强，只比较损失函数。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `bce`: `convnext_small.fb_in22k_ft_in1k_384`
- `asl`: `convnext_small.fb_in22k_ft_in1k_384`
- `distribution_balanced`: `convnext_small.fb_in22k_ft_in1k_384`
- `asl_aprank`: `convnext_small.fb_in22k_ft_in1k_384`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/bce.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
