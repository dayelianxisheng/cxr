# Subgroup robustness

面向 AP-only、单图、多图与 unknown/scanned 子组的训练方案。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `view_dropout`: `convnext_small.fb_in22k_ft_in1k_384`
- `image_aux`: `convnext_small.fb_in22k_ft_in1k_384`
- `consistency`: `convnext_small.fb_in22k_ft_in1k_384`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/view_dropout.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
