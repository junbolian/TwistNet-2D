### Main results

Mean test accuracy (%) ± one standard deviation over 30 runs (DTD) and 15 runs (other benchmarks). Average rank over all eight models; lower is better.

| Model | Params | DTD | FMD | CUB-200 | Flowers-102 | Avg. Acc. | Avg. Rank |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 11.20M | 45.5 ± 1.2 | 45.6 ± 4.3 | 61.7 ± 0.6 | 54.9 ± 0.5 | 51.91 | 4.25 |
| SE-ResNet-18 | 11.29M | 44.0 ± 1.0 | 43.5 ± 4.0 | 63.2 ± 0.6 | 56.8 ± 0.5 | 51.88 | 4.00 |
| ConvNeXtV2-Nano | 15.01M | 37.2 ± 1.1 | 33.9 ± 4.5 | 53.3 ± 2.9 | 56.2 ± 0.6 | 45.17 | 6.50 |
| FastViT-SA12 | 10.60M | 48.4 ± 1.3 | 47.1 ± 3.1 | 58.6 ± 0.6 | 69.2 ± 1.0 | 55.85 | 2.25 |
| RepViT-M1.5 | 13.67M | 45.4 ± 1.4 | 39.2 ± 3.4 | 65.2 ± 0.8 | 59.7 ± 1.1 | 52.38 | 3.50 |
| **TwistNet-18** | 11.59M | 49.1 ± 1.8 | 45.9 ± 3.8 | 65.4 ± 1.0 | 63.3 ± 0.8 | 55.91 | 1.50 |
| ConvNeXt-Tiny | 27.86M | 33.0 ± 3.6 | 31.0 ± 3.6 | 38.3 ± 1.0 | 45.0 ± 1.1 | 36.81 | 8.00 |
| Swin-Tiny | 27.56M | 41.8 ± 1.4 | 36.2 ± 2.5 | 42.3 ± 0.9 | 56.3 ± 0.9 | 44.15 | 6.00 |

### Selected recipes

| Model | DTD | FMD | CUB-200 | Flowers-102 |
|---|---|---|---|---|
| ResNet-18 | SGD, 0.1 | SGD, 0.1 | SGD, 0.1 | AdamW, 1e-3 |
| SE-ResNet-18 | SGD, 0.1 | AdamW, 5e-4 | SGD, 0.1 | AdamW, 1e-3 |
| ConvNeXtV2-Nano | AdamW, 2.5e-4 | AdamW, 2.5e-4 | AdamW, 1e-3 | AdamW, 2.5e-4 |
| FastViT-SA12 | AdamW, 1e-3 | SGD, 0.1 | AdamW, 1e-3 | AdamW, 1e-3 |
| RepViT-M1.5 | SGD, 0.1 | AdamW, 1e-3 | SGD, 0.1 | SGD, 0.1 |
| TwistNet-18 | AdamW, 1e-3 | AdamW, 5e-4 | SGD, 0.1 | SGD, 0.1 |
| ConvNeXt-Tiny | AdamW, 5e-4 | AdamW, 2.5e-4 | AdamW, 2.5e-4 | AdamW, 5e-4 |
| Swin-Tiny | AdamW, 2.5e-4 | SGD, 0.025 | AdamW, 2.5e-4 | AdamW, 2.5e-4 |

### Component analysis

Each variant changes one component of TwistNet-18 and is trained with TwistNet-18's selected recipe on the same runs. Mean test accuracy (%) ± one standard deviation.

| Variant | Params | DTD | FMD | CUB-200 | Flowers-102 | Avg. |
|---|---|---|---|---|---|---|
| TwistNet-18 (product pairing) | 11.59M | 49.1 ± 1.8 | 45.9 ± 3.8 | 65.4 ± 1.0 | 63.3 ± 0.8 | 55.91 |
| Additive pairing | 11.59M | 49.1 ± 1.7 | 45.6 ± 3.0 | 65.5 ± 0.6 | 63.4 ± 0.8 | 55.91 |
| Learned mixing, 1x1 convolution | 11.60M | 47.8 ± 1.8 | 45.2 ± 3.9 | 65.4 ± 0.7 | 63.0 ± 0.7 | 55.35 |
| Same position (identity) | 11.59M | 48.1 ± 2.0 | 45.9 ± 4.5 | 65.4 ± 0.7 | 63.5 ± 0.8 | 55.72 |
| Frozen one-pixel shift | 11.59M | 49.1 ± 1.7 | 45.5 ± 3.8 | 65.0 ± 0.6 | 63.0 ± 0.8 | 55.64 |
| Directional kernels, small projection | 11.59M | 49.2 ± 1.7 | 45.6 ± 3.7 | 65.7 ± 0.6 | 65.3 ± 0.7 | 56.44 |
| Without AIS | 11.53M | 47.2 ± 1.9 | 45.4 ± 4.3 | 65.3 ± 0.7 | 63.1 ± 0.8 | 55.24 |
| Without branch (backbone only) | 11.20M | 48.5 ± 1.9 | 44.9 ± 3.4 | 64.9 ± 0.6 | 63.1 ± 0.7 | 55.36 |

### Validation accuracy of every recipe (fold 1, seed 42)

| Benchmark | Model | SGD, 0.025 | SGD, 0.05 | SGD, 0.1 | AdamW, 2.5e-4 | AdamW, 5e-4 | AdamW, 1e-3 |
|---|---|---|---|---|---|---|---|
| DTD | ResNet-18 | 32.8 | 38.0 | **45.5** | 35.8 | 38.1 | 42.1 |
| DTD | SE-ResNet-18 | 29.9 | 37.2 | **43.5** | 37.3 | 40.1 | 42.5 |
| DTD | ConvNeXtV2-Nano | 25.6 | 29.1 | 30.4 | **37.3** | 36.2 | 34.0 |
| DTD | FastViT-SA12 | 35.9 | 42.3 | 47.4 | 34.9 | 42.7 | **47.8** |
| DTD | RepViT-M1.5 | 31.6 | 39.8 | **45.5** | 33.2 | 41.4 | 44.3 |
| DTD | TwistNet-18 | 39.0 | 46.5 | 48.9 | 46.7 | 48.7 | **50.6** |
| DTD | ConvNeXt-Tiny | 12.0 | 11.9 | 10.6 | 32.6 | **36.1** | 32.2 |
| DTD | Swin-Tiny | 30.7 | 31.9 | 31.1 | **43.1** | 23.5 | 5.1 |
| FMD | ResNet-18 | 42.0 | 43.5 | **51.5** | 46.0 | 46.5 | 46.5 |
| FMD | SE-ResNet-18 | 43.5 | 44.0 | 47.0 | 47.5 | **50.5** | 49.0 |
| FMD | ConvNeXtV2-Nano | 31.0 | 31.0 | 28.5 | **38.0** | 37.0 | 36.0 |
| FMD | FastViT-SA12 | 48.0 | 51.0 | **53.0** | 46.5 | 50.5 | 53.0 |
| FMD | RepViT-M1.5 | 40.5 | 42.5 | 44.5 | 40.5 | 47.5 | **49.0** |
| FMD | TwistNet-18 | 48.0 | 47.5 | 50.5 | 46.5 | **51.5** | 51.0 |
| FMD | ConvNeXt-Tiny | 25.5 | 27.0 | 23.0 | **35.5** | 34.5 | 29.5 |
| FMD | Swin-Tiny | **41.5** | 39.0 | 36.0 | 41.5 | 30.0 | 18.5 |
| CUB-200 | ResNet-18 | 30.1 | 52.3 | **62.1** | 42.6 | 53.3 | 57.9 |
| CUB-200 | SE-ResNet-18 | 26.5 | 51.3 | **62.3** | 43.9 | 52.8 | 58.3 |
| CUB-200 | ConvNeXtV2-Nano | 31.9 | 29.9 | 23.7 | 44.6 | 49.2 | **51.8** |
| CUB-200 | FastViT-SA12 | 42.1 | 50.6 | 52.6 | 48.6 | 54.9 | **58.9** |
| CUB-200 | RepViT-M1.5 | 48.4 | 60.3 | **65.9** | 49.9 | 50.3 | 56.8 |
| CUB-200 | TwistNet-18 | 51.6 | 60.8 | **66.8** | 59.4 | 62.4 | 62.4 |
| CUB-200 | ConvNeXt-Tiny | 2.3 | 2.5 | 3.2 | **39.2** | 36.7 | 30.9 |
| CUB-200 | Swin-Tiny | 27.5 | 30.9 | 25.5 | **39.9** | 1.3 | 1.2 |
| Flowers-102 | ResNet-18 | 40.5 | 48.4 | 59.8 | 50.6 | 57.3 | **60.0** |
| Flowers-102 | SE-ResNet-18 | 38.2 | 45.4 | 57.0 | 52.4 | 56.9 | **61.2** |
| Flowers-102 | ConvNeXtV2-Nano | 45.5 | 53.1 | 53.8 | **65.0** | 62.5 | 64.5 |
| Flowers-102 | FastViT-SA12 | 55.0 | 64.5 | 73.4 | 59.9 | 67.7 | **73.6** |
| Flowers-102 | RepViT-M1.5 | 49.0 | 61.0 | **66.7** | 57.0 | 61.3 | 64.0 |
| Flowers-102 | TwistNet-18 | 57.0 | 63.3 | **69.0** | 62.8 | 65.5 | 67.9 |
| Flowers-102 | ConvNeXt-Tiny | 10.1 | 9.6 | 9.7 | 47.4 | **52.1** | 51.9 |
| Flowers-102 | Swin-Tiny | 47.0 | 54.8 | 53.5 | **64.1** | 56.9 | 15.6 |

### Paired differences of the component analysis (variant minus TwistNet-18)

| Variant | DTD mean | SD | H/L/E | FMD mean | SD | H/L/E | CUB-200 mean | SD | H/L/E | Flowers-102 mean | SD | H/L/E |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Additive pairing | +0.08 | 1.28 | 17/13/0 | -0.27 | 3.14 | 7/7/1 | +0.10 | 1.05 | 8/7/0 | +0.08 | 0.79 | 7/8/0 |
| Learned mixing, 1x1 convolution | -1.27 | 2.22 | 6/24/0 | -0.70 | 2.68 | 6/8/1 | +0.03 | 1.21 | 9/6/0 | -0.28 | 0.69 | 6/9/0 |
| Same position (identity) | -0.92 | 2.05 | 9/21/0 | +0.00 | 2.52 | 6/6/3 | +0.00 | 0.72 | 5/10/0 | +0.16 | 1.04 | 7/8/0 |
| Frozen one-pixel shift | +0.02 | 1.84 | 16/14/0 | -0.37 | 2.57 | 7/8/0 | -0.38 | 1.05 | 3/12/0 | -0.33 | 0.81 | 4/11/0 |
| Directional kernels, small projection | +0.15 | 1.49 | 13/17/0 | -0.30 | 2.15 | 6/9/0 | +0.32 | 1.28 | 8/7/0 | +1.96 | 0.76 | 15/0/0 |
| Without AIS | -1.85 | 1.66 | 3/27/0 | -0.53 | 2.97 | 6/5/4 | -0.09 | 1.46 | 7/8/0 | -0.20 | 0.92 | 6/9/0 |
| Without branch (backbone only) | -0.51 | 1.91 | 10/19/1 | -0.97 | 2.68 | 4/8/3 | -0.49 | 1.37 | 4/11/0 | -0.21 | 1.10 | 7/7/1 |
