# 固定轮数训练复现

在仓库根目录运行。安装 Python 3.11+、支持 CUDA 的 PyTorch 和 torchvision，以及 timm、safetensors、PyYAML、NumPy、Pillow、scikit-learn。验证环境为 Python 3.12.15、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、timm 1.0.20、CUDA 12.8、cuDNN 9.10.2。

## 数据和权重

将赛方开发集整理成以下结构，保留原图文件名和两份清单。

```text
official_data/
├── train_manifest.csv
├── valid_manifest.csv
├── train/<Subject_id>/<Study_id>/<图片文件>
└── valid/<Subject_id>/<Study_id>/<图片文件>
```

按 [ConvNeXt-Base 权重](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384)和 [ViT-Small 权重](https://huggingface.co/timm/vit_small_patch16_384.augreg_in21k_ft_in1k/tree/5f8acaf9682ac7cc52cdef292a57dbfeca413a26) 下载通用初始化权重，保存为 `upstream_weights/convnext_base.safetensors` 和 `upstream_weights/vit_small.safetensors`。命令中的三个目录可替换成运行机器上的实际路径。

## 正式训练

```bash
python solutions/23_fixed_trainval_20261206/quad/reproduce.py --data-root ./official_data --weights-dir ./upstream_weights --output ./training_runs
```

默认依次运行 Pad768、Matched Top-3、ViT-S 448 和 ViT-S 768，固定训练 5、5、7、7 轮。单独运行其中一支时，加上 `--model pad768`、`--model matched`、`--model vit448` 或 `--model vit768`。

## 验证能否运行

```bash
python solutions/23_fixed_trainval_20261206/quad/reproduce.py --data-root ./official_data --weights-dir ./upstream_weights --output ./training_runs --smoke
```

`--smoke` 每支只运行两个训练批次。入口会按当前数据目录重写清单内的图片路径，校验 46,013 张图、28,072 个 study 和初始权重哈希。新运行目录下的 `run.log` 记录四支的命令及输出，正式训练在 `runs/<方案>/<模型>/` 保存 `final.pt` 和 `completed.json`。
