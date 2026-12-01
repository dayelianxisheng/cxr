# CXR training solutions

胸片多标签、多视图 study 分类训练仓库。每个 `solutions/` 子目录都是完整独立方案，允许代码重复，成员可以单独复制、修改和运行；同一模型系列的多个规模放在同一个方案目录。

## Repository policy

本仓库只包含训练、训练期验证和实验管理内容，不包含比赛推理包、ONNX/TensorRT、测试集调参、提交文件、数据或模型权重。

## Quick start

```bash
python tools/validate_solutions.py
cp server/env.example server/.env
# 编辑本机路径
bash solutions/06_efficientnet/run.sh solutions/06_efficientnet/configs/b0.yaml
```

103 串行架构搜索：

```bash
bash server/launch_103.sh cxr_architecture queues/architecture_sweep.sh
```

## Layout

- `solutions/`: 完整独立训练方案。
- `queues/`: 预先登记的串行实验队列。
- `server/`: 103 启动和监控脚本。
- `docs/`: 数据格式、规则和实验登记。
- `results/`: 可提交的指标摘要，不含权重和逐样本预测。
