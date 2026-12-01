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

Eight architectures are trained from scratch, each tuned on every benchmark over the same six SGD and AdamW recipes, with selection on validation data. TwistNet-18 attains the best average rank over DTD, FMD, CUB-200, and Flowers-102. It exceeds four of the five parameter-matched baselines by 3.5 to 10.7 points in mean accuracy (Holm-adjusted p < 0.001), and its mean accuracy is equivalent to that of the strongest baseline, FastViT-SA12, within one point (two one-sided tests). Matched controls locate the sources of this accuracy. Starting all batch-normalization scales at one, instead of the zero initialization of the timm residual networks, raises ResNet-18 by 3.2 points on CUB-200 under an identical recipe, and a ResNet-18 with this initialization, tuned on the same grid, ranks third. The branch raises this backbone on every benchmark, by 0.8 points on average, although no single-benchmark gain is statistically significant. An additive pairing is equivalent to the multiplicative one within one point, and the gain of the directional variant on Flowers-102 comes from the small initialization of its projection.

Tag `v2.2` of this repository holds the code, configurations, partitions and per-run results for the paper. Every number in the paper's tables is regenerated from the per-run results: the main comparison and the component analysis by `scripts/make_tables.py`, the confidence intervals and Figs. 4 and 5 by `scripts/paired_stats.py` and `scripts/make_figures.py`, and the tuned reference, the initialization variants, the adjusted p-values and the equivalence tests by `scripts/control_stats.py`.

## Results

The numbers below are generated from [results/runs.csv](results/runs.csv) by `scripts/make_tables.py`, whose full output, including the validation accuracy of every recipe and the paired differences of the component analysis, is in [results/tables/tables.md](results/tables/tables.md). The rows of the tuned reference and of the two initialization variants come from [results/runs_controls.csv](results/runs_controls.csv) through `scripts/control_stats.py` ([results/control_stats.json](results/control_stats.json)).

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
| *Reference: ResNet-18 (unit BN)* | 11.20M | 48.5 ± 1.9 | 44.0 ± 4.0 | 64.9 ± 0.6 | 63.1 ± 0.7 | 55.12 | – |

The reference is ResNet-18 with all batch-normalization scales initialized at one (model `twistnet18_nobranch`, the backbone of TwistNet-18), tuned on the same six recipes. It is not ranked; counted as a ninth model, it ranks third (3.00), and TwistNet-18 keeps the best mean rank (1.50). TwistNet-18 exceeds it on all four benchmarks, by 0.79 ± 1.11 points on average; no single-benchmark difference is significant after Holm adjustment.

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
| ResNet-18 (unit BN) | AdamW, 1e-3 | SGD, 0.1 | SGD, 0.1 | SGD, 0.1 |

On DTD, CUB-200, and Flowers-102 the reference selects the recipe of TwistNet-18, so its runs there are the component runs of `twistnet18_nobranch`; its FMD runs are in `results/runs_controls.csv`.

### Component analysis

Each variant changes one component of TwistNet-18 and is trained with TwistNet-18's selected recipe on the same runs. Mean test accuracy (%) ± one standard deviation.

| Variant | Params | DTD | FMD | CUB-200 | Flowers-102 | Avg. |
|---|---|---|---|---|---|---|
| TwistNet-18 (product pairing) | 11.59M | 49.1 ± 1.8 | 45.9 ± 3.8 | 65.4 ± 1.0 | 63.3 ± 0.8 | 55.91 |
| Additive pairing | 11.59M | 49.1 ± 1.7 | 45.6 ± 3.0 | 65.5 ± 0.6 | 63.4 ± 0.8 | 55.91 |
| Learned mixing, 1x1 convolution | 11.60M | 47.8 ± 1.8 | 45.2 ± 3.9 | 65.4 ± 0.7 | 63.0 ± 0.7 | 55.35 |
| Same position (identity) | 11.59M | 48.1 ± 2.0 | 45.9 ± 4.5 | 65.4 ± 0.7 | 63.5 ± 0.8 | 55.72 |
| Frozen one-pixel shift | 11.59M | 49.1 ± 1.7 | 45.5 ± 3.8 | 65.0 ± 0.6 | 63.0 ± 0.8 | 55.64 |
| Directional kernels, default projection | 11.59M | – | – | – | 63.1 ± 0.8 | – |
| Default kernels, projection at std 0.01 | 11.59M | – | – | – | 64.8 ± 0.8 | – |
| Directional kernels, small projection | 11.59M | 49.2 ± 1.7 | 45.6 ± 3.7 | 65.7 ± 0.6 | 65.3 ± 0.7 | 56.44 |
| Without AIS | 11.53M | 47.2 ± 1.9 | 45.4 ± 4.3 | 65.3 ± 0.7 | 63.1 ± 0.8 | 55.24 |
| Without branch (backbone only) | 11.20M | 48.5 ± 1.9 | 44.9 ± 3.4 | 64.9 ± 0.6 | 63.1 ± 0.7 | 55.36 |

<p align="center">
  <img src="assets/component_differences.png" width="800">
</p>

Each gray point is one run: the test accuracy of the variant minus that of TwistNet-18 on the same partition with the same seed. Horizontal bars show 95% confidence intervals.

The two single-change variants are trained on Flowers-102, where the directional variant differs from TwistNet-18. Directional kernels alone change the accuracy by -0.23 ± 1.79 points; the small projection alone raises it by 1.49 ± 1.78 points. After Holm adjustment over the 30 comparisons of the component analysis, no difference is significant. The additive pairing is equivalent to the product within one point (90% interval -0.97 to 0.97).

| Variant | Model name |
|---|---|
| TwistNet-18 | `twistnet18` |
| Additive pairing, psi(a, b) = a + b | `twistnet18_additive` |
| Learned mixing, 1x1 conv + BN + ReLU from [z; z~] to the 36 pair channels | `twistnet18_mix1x1` |
| Same position (no displacement) | `twistnet18_identity` |
| Frozen one-pixel shift in direction theta_k | `twistnet18_frozenshift` |
| Directional kernels (Eq. 3), default projection | `twistnet18_dirkernel` |
| Default kernels, projection with std 0.01 | `twistnet18_smallproj` |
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

Controls (69 runs): the reference ResNet-18 with unit batch-normalization scales on the six-recipe grid (24 tuning runs, which bring the tuning to 216 runs over nine configurations, and 15 FMD runs at its selected recipe), and the two initialization variants on Flowers-102 (30 runs). The variants need the model names `twistnet18_dirkernel` and `twistnet18_smallproj` of `models.py`.

```bash
python scripts/run_controls.py tune --data $DATA
python scripts/run_controls.py select          # writes configs/selected_recipes_unitbn.yaml
python scripts/run_controls.py main --data $DATA
python scripts/run_controls.py components --data flowers102=data/flowers102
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

The p-values are adjusted by Holm's procedure within each table, separately for single-benchmark and averaged differences. Two models are called equivalent when the 90% confidence interval of their difference lies within ±1 point (two one-sided tests). These statistics, the rows of the reference and of the initialization variants, and the comparisons on test images not used by the recipe selection (DTD split 1; FMD without the partition whose test set is the tuning validation set) are computed by:

    python scripts/control_stats.py results/runs.csv results/runs_controls.csv scripts/paired_stats.py results/control_stats.json

## Repository layout

| Path | Content |
|---|---|
| `models.py` | TwistNet-18 (STCI head, MH-STCI, AIS, TwistBlock), its component variants, timm baselines |
| `datasets.py`, `transforms.py` | partitions, run-seeded loaders, augmentation |
| `train.py` | one training run |
| `configs/` | the six recipes and the selected recipe per model and benchmark |
| `scripts/run_sweeps.py` | tuning, main and component sweeps |
| `scripts/make_tables.py` | all tables from the per-run results |
| `scripts/paired_stats.py`, `scripts/make_figures.py` | confidence intervals of paired differences, Figs. 4 and 5 |
| `scripts/run_controls.py` | tuned unit-BN reference and initialization variants |
| `scripts/control_stats.py` | adjusted p-values, equivalence tests, statistics of the controls |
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
