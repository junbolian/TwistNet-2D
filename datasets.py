"""
Dataset loaders and partitions.

    dtd         47 classes, ten official splits (labels/{train,val,test}{1..10}.txt), 1880/1880/1880
    fmd         10 classes, five-fold rotation per seed, 600/200/200
    cub200      200 classes, official train/test split, 10% of the training images held out for
                validation (holdout drawn with random.Random(seed + fold)), 5395/599/5794
    flowers102  102 classes, official split (setid.mat), 1020/1020/6149; fold and seed unused

Pairing across models: the training loader shuffles with its own generator and draws the
augmentation of every sample from RNGs seeded by (seed, epoch, sample index), so batch order and
per-sample augmentation are functions of the run alone. train.py re-seeds both at every epoch.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ImageListDataset(Dataset):
    """Dataset from a list of (image_path, label) tuples."""

    def __init__(self, samples: List[Tuple[str, int]], transform: Callable = None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class EpochSeededDataset(Dataset):
    """Wraps the training dataset so that the augmentation of sample `idx` in epoch `epoch` is
    drawn from RNGs seeded by (seed, epoch, idx) alone. The augmentation stream is then
    independent of num_workers, of which worker loads which sample, of model construction, and of
    whether training was resumed. Call set_epoch(e) before each epoch; the training DataLoader
    must not use persistent workers, so that the workers see the current epoch."""

    def __init__(self, base: Dataset, seed: int):
        self.base = base
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        s = ((self.seed * 1_000_003 + self.epoch) * 10_000_019 + int(idx)) % (2 ** 31 - 1)
        in_main = torch.utils.data.get_worker_info() is None
        if in_main:  # num_workers=0: do not disturb the main-process RNG streams (mixup, drop path)
            st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        try:
            return self.base[idx]
        finally:
            if in_main:
                random.setstate(st[0]); np.random.set_state(st[1]); torch.set_rng_state(st[2])


# =============================================================================
# DTD: ten official splits
# =============================================================================

class DTDDataset(Dataset):
    """
    data_dir/
    |-- images/<47 classes>/*.jpg
    `-- labels/{train,val,test}{1..10}.txt
    """

    def __init__(self, data_dir: str, split: str = "train", fold: int = 1, transform: Callable = None):
        self.data_dir = Path(data_dir)
        self.transform = transform

        images_dir = self.data_dir / "images"
        self.classes = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        label_file = self.data_dir / "labels" / f"{split}{fold}.txt"
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")

        with open(label_file) as f:
            lines = [l.strip() for l in f if l.strip()]

        self.samples = []
        for line in lines:
            cls_name = line.split("/")[0]
            img_path = images_dir / line
            if img_path.exists():
                self.samples.append((str(img_path), self.class_to_idx[cls_name]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found for DTD {split} fold {fold}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# =============================================================================
# FMD: five-fold rotation per seed
# =============================================================================

def load_fmd(data_dir: str, fold: int = 1, seed: int = 42) -> Tuple[List, List, List, int]:
    """
    The images of each class are shuffled once per seed (random.Random(seed), shared by the five
    folds) and divided into five parts. Fold f tests on part f-1, validates on part f mod 5 and
    trains on the other three:

        fold 1: test 0, val 1, train 2,3,4      fold 4: test 3, val 4, train 0,1,2
        fold 2: test 1, val 2, train 0,3,4      fold 5: test 4, val 0, train 1,2,3
        fold 3: test 2, val 3, train 0,1,4

    data_dir/<10 classes>/*.jpg
    """
    data_dir = Path(data_dir)
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    rng = random.Random(seed)
    train_samples, val_samples, test_samples = [], [], []

    test_fold_idx = fold - 1
    val_fold_idx = (test_fold_idx + 1) % 5

    for cls_name in classes:
        cls_dir = data_dir / cls_name
        images = sorted([str(p) for p in cls_dir.glob("*.jpg")] +
                        [str(p) for p in cls_dir.glob("*.png")])
        rng.shuffle(images)

        n = len(images)
        fold_size = n // 5

        for i, img in enumerate(images):
            label = class_to_idx[cls_name]
            img_fold_idx = i // fold_size if i < fold_size * 5 else 4

            if img_fold_idx == test_fold_idx:
                test_samples.append((img, label))
            elif img_fold_idx == val_fold_idx:
                val_samples.append((img, label))
            else:
                train_samples.append((img, label))

    return train_samples, val_samples, test_samples, len(classes)


# =============================================================================
# CUB-200-2011: official split, 10% validation holdout
# =============================================================================

def load_cub200(data_dir: str, fold: int = 1, seed: int = 42) -> Tuple[List, List, List, int]:
    """
    Official train/test split. The training images are shuffled with random.Random(seed + fold)
    and the first 10% (599) form the validation set. Because the holdout depends on seed + fold,
    runs with equal seed + fold share it: the 15 runs (folds 1-5 x seeds 42-44) use 7 distinct
    holdouts (seed + fold = 43, ..., 49).

    data_dir/
    |-- images/<200 classes>/*.jpg
    |-- images.txt, image_class_labels.txt, train_test_split.txt
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"

    with open(data_dir / "images.txt") as f:
        id_to_path = {int(l.split()[0]): l.split()[1] for l in f}
    with open(data_dir / "train_test_split.txt") as f:
        id_to_train = {int(l.split()[0]): int(l.split()[1]) for l in f}
    with open(data_dir / "image_class_labels.txt") as f:
        id_to_label = {int(l.split()[0]): int(l.split()[1]) - 1 for l in f}

    rng = random.Random(seed + fold)
    train_images, test_samples = [], []

    for img_id, rel_path in id_to_path.items():
        img_path = str(images_dir / rel_path)
        label = id_to_label[img_id]
        if id_to_train[img_id] == 1:
            train_images.append((img_path, label))
        else:
            test_samples.append((img_path, label))

    rng.shuffle(train_images)
    val_size = len(train_images) // 10
    val_samples = train_images[:val_size]
    train_samples = train_images[val_size:]

    return train_samples, val_samples, test_samples, 200


# =============================================================================
# Flowers-102: official split
# =============================================================================

def load_flowers102(data_dir: str, fold: int = 1, seed: int = 42) -> Tuple[List, List, List, int]:
    """
    Official split from setid.mat (trnid / valid / tstid). fold and seed do not change it; runs
    differ only in training randomness (seeds 42-56).

    data_dir/
    |-- jpg/image_00001.jpg ...
    |-- imagelabels.mat
    `-- setid.mat
    """
    import scipy.io as sio

    data_dir = Path(data_dir)
    jpg_dir = data_dir / "jpg"

    labels = sio.loadmat(str(data_dir / "imagelabels.mat"))["labels"][0] - 1
    setid = sio.loadmat(str(data_dir / "setid.mat"))
    train_ids = setid["trnid"][0] - 1
    val_ids = setid["valid"][0] - 1
    test_ids = setid["tstid"][0] - 1

    def get_samples(ids):
        samples = []
        for idx in ids:
            img_path = jpg_dir / f"image_{idx+1:05d}.jpg"
            if img_path.exists():
                samples.append((str(img_path), int(labels[idx])))
        return samples

    return get_samples(train_ids), get_samples(val_ids), get_samples(test_ids), 102


LOADERS = {"fmd": load_fmd, "cub200": load_cub200, "flowers102": load_flowers102}


def get_partition(data_dir: str, dataset: str, fold: int, seed: int):
    """(train, val, test, num_classes) as lists of (image_path, label)."""
    if dataset == "dtd":
        parts = [DTDDataset(data_dir, s, fold) for s in ("train", "val", "test")]
        return parts[0].samples, parts[1].samples, parts[2].samples, len(parts[0].classes)
    return LOADERS[dataset](data_dir, fold, seed)


def get_dataloaders(
    data_dir: str,
    dataset: str = "dtd",
    fold: int = 1,
    train_transform: Callable = None,
    eval_transform: Callable = None,
    batch_size: int = 64,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Train, val and test loaders for dtd, fmd, cub200 or flowers102."""
    dataset = dataset.lower().replace("-", "_")

    if dataset == "dtd":
        train_ds = DTDDataset(data_dir, "train", fold, train_transform)
        val_ds = DTDDataset(data_dir, "val", fold, eval_transform)
        test_ds = DTDDataset(data_dir, "test", fold, eval_transform)
        num_classes = len(train_ds.classes)
    elif dataset in LOADERS:
        train_samples, val_samples, test_samples, num_classes = LOADERS[dataset](data_dir, fold, seed)
        train_ds = ImageListDataset(train_samples, train_transform)
        val_ds = ImageListDataset(val_samples, eval_transform)
        test_ds = ImageListDataset(test_samples, eval_transform)
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Supported: dtd, fmd, cub200, flowers102")

    # Shuffle order from a dedicated generator (re-seeded every epoch by train.py) and
    # augmentation from EpochSeededDataset: both are functions of (seed, epoch) only.
    train_ds = EpochSeededDataset(train_ds, seed)
    g = torch.Generator()
    g.manual_seed(seed)
    persist = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        generator=g, persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, num_classes
