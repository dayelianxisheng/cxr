# CAFormer

CAFormer 系列独立方案。

该目录是完整独立方案，不从其他 `solutions/` 目录导入代码。

## 变体

- `s18`: `caformer_s18.sail_in1k`
- `s36`: `caformer_s36.sail_in1k`

## 训练

```bash
export CXR_TRAIN_CSV=/path/to/train_manifest.csv
export CXR_VALID_CSV=/path/to/valid_manifest.csv
export CXR_OUTPUT_ROOT=/path/to/runs
bash run.sh configs/s18.yaml
```

默认使用完整参数训练、10 epoch、早停 patience=3。配置和命令行参数会写入运行目录。
