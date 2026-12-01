# ConvNeXt multi-view heads

固定 ConvNeXt-Small，只比较 study 多图聚合和分类头。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `linear`: `convnext_small.fb_in22k_ft_in1k_384`
- `classwise_mil`: `convnext_small.fb_in22k_ft_in1k_384`
- `cross_view`: `convnext_small.fb_in22k_ft_in1k_384`
- `spatial_csra`: `convnext_small.fb_in22k_ft_in1k_384`
- `chexfusion_lite`: `convnext_small.fb_in22k_ft_in1k_384`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/linear.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
