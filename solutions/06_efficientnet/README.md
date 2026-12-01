# EfficientNet B0-B6

EfficientNet B0 至 B6 的统一系列比较。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `b0`: `tf_efficientnet_b0.ap_in1k`
- `b1`: `tf_efficientnet_b1.ap_in1k`
- `b2`: `tf_efficientnet_b2.ap_in1k`
- `b3`: `tf_efficientnet_b3.ap_in1k`
- `b4`: `tf_efficientnet_b4.ap_in1k`
- `b5`: `tf_efficientnet_b5.ap_in1k`
- `b6`: `tf_efficientnet_b6.ap_in1k`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/b0.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
