# Vision Transformer

ViT Tiny、Small、Base 系列。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `tiny`: `vit_tiny_patch16_384.augreg_in21k_ft_in1k`
- `small`: `vit_small_patch16_384.augreg_in21k_ft_in1k`
- `base`: `vit_base_patch16_384.augreg_in21k_ft_in1k`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/tiny.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
