# Swin Transformer

Swin 与 Swin V2 系列。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `swin_tiny`: `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`
- `swin_small`: `swin_small_patch4_window7_224.ms_in22k_ft_in1k`
- `swinv2_small`: `swinv2_small_window8_256.ms_in1k`
- `swinv2_base`: `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/swin_tiny.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
