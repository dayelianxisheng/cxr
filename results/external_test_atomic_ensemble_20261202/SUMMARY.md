# 严格单模型融合结果（2026-12-02）

> 本轮beam搜索已被 `external_test_atomic_exhaustive_20261202`全组合搜索取代，后续以全量搜索结果为准。

本目录只使用18个独立训练网络的预测，已排除全部 `legacy_*` 历史提交及历史多模型融合文件。

## 最佳两模型

- ConvNeXt Base 448 RRC4：0.700
- MaxViT Tiny 384：0.300
- Official Primary：0.594934

## 最佳三模型

- ConvNeXt Base 448 RRC4：0.650
- MaxViT Tiny 384：0.189
- RegNetY-8GF：0.161
- Official Primary：0.597061

## 最佳四模型

- ConvNeXt Base 448 RRC4：0.612
- MaxViT Tiny 384：0.100
- RegNetY-8GF：0.135
- NFNet-F0：0.153
- Macro AUC-10：0.779268
- Macro AUC-9：0.776892
- Macro AP-9：0.419097
- Official Primary：0.597995

## 口径纠正

此前的 0.600850 是四个预测文件融合，其中两个 `legacy_*` 文件本身包含多个底层网络，因此不能称为严格四模型融合。
