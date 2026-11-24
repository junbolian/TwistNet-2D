# TwistNet-2D: Gated Local Channel Interaction for Texture Recognition Trained from Scratch

<p align="center">
  <img src="assets/architecture.png" width="800">
</p>

<p align="center">
  <a href="#results">Results</a> &ensp;
  <a href="#installation">Installation</a> &ensp;
  <a href="#protocol">Protocol</a> &ensp;
  <a href="#reproduction">Reproduction</a> &ensp;
  <a href="#citation">Citation</a>
</p>

TwistNet-2D adds a gated local channel-interaction branch to the residual blocks of a ResNet. Each of four heads reduces the block activation to eight channels and pairs them, at every position, with a copy filtered by a learnable 3x3 depthwise kernel. Adaptive Interaction Selection (AIS) reweights the concatenated heads according to image content, and a sigmoid gate injects their projection into the residual sum. The branch adds 3.5% parameters and 2% FLOPs to ResNet-18.

Eight architectures are trained from scratch, each tuned on every benchmark over the same six SGD and AdamW recipes, with selection on validation data. TwistNet-18 attains the best average rank over DTD, FMD, CUB-200, and Flowers-102. Its mean accuracy matches that of the strongest baseline, FastViT-SA12, and exceeds that of the other four parameter-matched baselines by 3.5 to 10.7 points. Matched controls identify two sources of this accuracy. Starting all batch-normalization scales at one, instead of the zero initialization of the timm residual networks, raises ResNet-18 by 3.2 points on CUB-200 under an identical recipe. The branch adds a gain on every benchmark, and a joint initialization of its kernels and projection raises this gain to 2.2 points on Flowers-102. An additive pairing with the same parameters reaches the accuracy of the multiplicative one.

Tag `v2.1` of this repository holds the code, configurations, partitions and per-run results for the paper; every number in the paper's tables is regenerated from the per-run results by `scripts/make_tables.py`, and the confidence intervals and Figs. 4 and 5 by `scripts/paired_stats.py` and `scripts/make_figures.py`.

## Results

All numbers below are generated from [results/runs.csv](results/runs.csv) by `scripts/make_tables.py`; the full output, including the validation accuracy of every recipe and the paired differences of the component analysis, is in [results/tables/tables.md](results/tables/tables.md).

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

Parameters for 47 classes. FLOPs at 224x224 (`python compute_flops.py`): TwistNet-18 1.85G, ResNet-18 1.82G.

<p align="center">
  <img src="assets/paired_differences.png" width="800">
</p>

Each gray point is one run: the test accuracy of TwistNet-18 minus that of the baseline trained on the same partition with the same seed. Diamonds mark the mean difference. Horizontal bars show 95% confidence intervals.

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

<p align="center">
  <img src="assets/component_differences.png" width="800">
</p>

Each gray point is one run: the test accuracy of the variant minus that of TwistNet-18 on the same partition with the same seed. Horizontal bars show 95% confidence intervals.

| Variant | Model name |
|---|---|
| TwistNet-18 | `twistnet18` |
| Additive pairing, psi(a, b) = a + b | `twistnet18_additive` |
| Learned mixing, 1x1 conv + BN + ReLU from [z; z~] to the 36 pair channels | `twistnet18_mix1x1` |
| Same position (no displacement) | `twistnet18_identity` |
| Frozen one-pixel shift in direction theta_k | `twistnet18_frozenshift` |
| Directional kernels (Eq. 3) and projection with std 0.01 | `twistnet18_directional` |
| Without AIS | `twistnet18_noais` |
| Without branch (backbone of TwistNet-18) | `twistnet18_nobranch` |

## Installation

```bash
git clone https://github.com/junbolian/TwistNet-2D.git
cd TwistNet-2D
conda create -n twistnet python=3.10
conda activate twistnet
pip install -r requirements.txt
python test_models.py
```

The runs of the paper used PyTorch 2.5.1 (CUDA 12.4), torchvision 0.20.1 and timm 1.0.30 on NVIDIA RTX A6000 GPUs.

Data preparation: see [DATASET.md](DATASET.md).

## Protocol

| Benchmark | Partitions | Train / val / test | Runs |
|---|---|---|---|
| DTD | ten official splits, seeds 42, 43, 44 | 1,880 / 1,880 / 1,880 | 30 |
| FMD | five-fold rotation per seed, seeds 42, 43, 44 | 600 / 200 / 200 | 15 |
| CUB-200 | official train/test split, 10% validation holdout, folds 1-5, seeds 42, 43, 44 | 5,395 / 599 / 5,794 | 15 |
| Flowers-102 | official split, seeds 42 to 56 | 1,020 / 1,020 / 6,149 | 15 |

- **FMD.** The images of each class are shuffled once per seed and divided into five parts; fold f tests on part f, validates on the next part and trains on the remaining three. Lists: [splits/fmd.csv](splits/fmd.csv).
- **CUB-200.** The validation holdout of a run is drawn with `random.Random(seed + fold)`, so runs with equal seed + fold share it: the 15 runs use 7 distinct holdouts. Lists: [splits/cub200_val.csv](splits/cub200_val.csv).
- **DTD, Flowers-102.** Official splits shipped with the datasets.
- **Tuning.** Each architecture is trained with each of the six recipes ([configs/recipes.yaml](configs/recipes.yaml)) on the first partition with seed 42. The recipe with the highest validation accuracy is selected; exact ties go to SGD. The test partition is not evaluated during tuning. The selection is in [configs/selected_recipes.yaml](configs/selected_recipes.yaml). The component variants use TwistNet-18's selected recipe.
- **Training.** 200 epochs, batch 64, 10-epoch linear warmup from 0.1 x lr, cosine decay, AMP, gradient clipping 1.0, RandomResizedCrop (0.2-1.0, bicubic), horizontal flip, RandAugment (n=2, m=9), mixup 0.8 / CutMix 1.0, label smoothing 0.1. SGD recipes: Nesterov momentum 0.9, weight decay 1e-4, lr 0.025 / 0.05 / 0.1, minimum lr 1e-5. AdamW recipes: weight decay 0.05 (not on normalization, bias, scalar and per-channel scale parameters or position embeddings), stochastic depth 0.1 (timm RepViT-M1.5 runs without it), lr 2.5e-4 / 5e-4 / 1e-3, minimum lr 1e-6.
- **Evaluation.** Within a run, the checkpoint with the highest validation accuracy is evaluated once on the test partition.
- **Pairing.** The partition, the batch order and the per-sample augmentation are functions of the run (seed, epoch, sample index), so all models see the same images in the same order with the same augmentations. The mixup/CutMix partner permutation is drawn from the CUDA generator, which stochastic depth also uses; after the first batch of each epoch it is shared only by models that make the same stochastic-depth calls (for example all component variants of one benchmark). Comparisons are paired by partition and seed.

## Reproduction

Regenerate every table from the per-run results, without training:

```bash
python scripts/make_tables.py --runs results/runs.csv --out results/tables --markdown
```

Train from scratch (the sweep runner calls `train.py`; completed runs are skipped, interrupted runs resumed; use `--shard k/n` to split a phase over GPUs):

```bash
DATA=dtd=data/dtd,fmd=data/fmd,cub200=data/cub200,flowers102=data/flowers102

# 1. Tuning: 8 models x 6 recipes x 4 benchmarks (192 runs), validation only
python scripts/run_sweeps.py tune --data $DATA

# 2. Recipe selection from the tuning runs
python scripts/make_tables.py --runs runs/tune --out results/tables --selected-out configs/selected_recipes.yaml

# 3. Main comparison: 8 models x 75 runs (600 runs)
python scripts/run_sweeps.py main --data $DATA

# 4. Component variants: 7 variants x 75 runs (525 runs)
python scripts/run_sweeps.py components --data $DATA

# 5. Tables
python scripts/make_tables.py --runs runs --out results/tables --csv-out results/runs.csv --markdown
```

A single run:

```bash
python train.py --dataset dtd --data_dir data/dtd --model twistnet18 --recipe adamw_lr1e-3 --fold 1 --seed 42 --run_dir runs/main
```

`train.py` requires a recipe (`--recipe NAME` or `--optimizer` and `--lr`). cuDNN autotuning is enabled, so retraining reproduces the results up to GPU non-determinism, not bit for bit. Parameters and FLOPs: `python compute_flops.py`. Partition lists: `python scripts/export_splits.py --fmd data/fmd --cub200 data/cub200`.

## Confidence intervals

Paired differences with 95% confidence intervals that account for repeated seeds and overlapping partitions (Section S1 of the Supplementary Material), and Figs. 4 and 5:

    python scripts/paired_stats.py results/runs.csv results/paired_stats.json
    python scripts/make_figures.py results/runs.csv results/paired_stats.json results/figures

## Repository layout

| Path | Content |
|---|---|
| `models.py` | TwistNet-18 (STCI head, MH-STCI, AIS, TwistBlock), its component variants, timm baselines |
| `datasets.py`, `transforms.py` | partitions, run-seeded loaders, augmentation |
| `train.py` | one training run |
| `configs/` | the six recipes and the selected recipe per model and benchmark |
| `scripts/run_sweeps.py` | tuning, main and component sweeps |
| `scripts/make_tables.py` | all tables from the per-run results |
| `scripts/export_splits.py` | FMD and CUB-200 partition lists |
| `results/` | per-run results and generated tables ([results/README.md](results/README.md)) |
| `splits/` | FMD and CUB-200 partition lists |

## Citation

```bibtex
@article{lian2026twistnet,
  title={TwistNet-2D: Gated Local Channel Interaction for Texture Recognition Trained from Scratch},
  author={Junbo Jacob Lian and Feng Xiong and Yujun Sun and Kaichen Ouyang and Zong Ke and Mingyang Yu and Shengwei Fu and Rui Zhong and Yujun Zhang and Huiling Chen},
  year={2026}
}
```

## License

This project is released under the MIT License.

## Acknowledgements

- [timm](https://github.com/huggingface/pytorch-image-models) for the baseline implementations
- [fvcore](https://github.com/facebookresearch/fvcore) for FLOPs counting
