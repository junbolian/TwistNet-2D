#!/usr/bin/env python3
"""
Train one model on one partition of one benchmark, from scratch.

The recipe is given by name (configs/recipes.yaml) or explicitly by --optimizer and --lr:

    python train.py --dataset dtd --data_dir data/dtd --model twistnet18 \
        --recipe adamw_lr1e-3 --fold 1 --seed 42 --run_dir runs/main

Shared settings (defaults): 200 epochs, batch 64, 10-epoch linear warmup, cosine decay, AMP,
gradient clipping 1.0, RandomResizedCrop (0.2-1.0, bicubic), horizontal flip, RandAugment
(n=2, m=9), mixup 0.8 / CutMix 1.0, label smoothing 0.1.

Seeding: the model is initialized after seed_everything(seed). At the start of every epoch
seed_epoch() re-seeds python, numpy, torch CPU/CUDA, the shuffle generator and the per-sample
augmentation seed from (seed, epoch), so partition, batch order and per-sample augmentation are
functions of the run alone. The mixup/CutMix partner permutation is drawn from the CUDA RNG,
which stochastic depth also uses, so after the first batch of an epoch it is shared only by
models with the same stochastic-depth calls per batch.

The checkpoint with the highest validation accuracy is evaluated once on the test partition
(skipped with --skip_test, used for tuning). Writes config.json, log.jsonl, best.pt and
results.json to <run_dir>/<dataset>_fold<f>_<model>_<recipe>_seed<s>/.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from datasets import get_dataloaders
from models import build_model, count_params
from transforms import build_eval_transform, build_train_transform

RECIPES_FILE = ROOT / "configs" / "recipes.yaml"
FAMILY_DEFAULTS = {
    "sgd": dict(weight_decay=1e-4, drop_path=0.0, min_lr=1e-5),
    "adamw": dict(weight_decay=0.05, drop_path=0.1, min_lr=1e-6),
}


def load_recipes():
    with open(RECIPES_FILE) as f:
        return yaml.safe_load(f)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def seed_epoch(seed: int, epoch: int, train_loader):
    """Re-seed every RNG used in training at the start of each epoch from (seed, epoch).
    Main process: python random and numpy (mixup/cutmix), torch CPU and CUDA (drop path).
    Training loader: shuffle generator and the per-sample augmentation seed
    (EpochSeededDataset). Resuming at an epoch boundary then reproduces the uninterrupted RNG
    streams. cuDNN kernels with benchmark=True remain non-deterministic."""
    s = (int(seed) * 1_000_003 + int(epoch)) % (2 ** 31 - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    gen = getattr(train_loader, "generator", None)
    if gen is not None:
        gen.manual_seed(s + 7919)
    ds = train_loader.dataset
    if hasattr(ds, "set_epoch"):
        ds.set_epoch(epoch)


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_dump(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def adamw_param_groups(model, weight_decay):
    """No weight decay on biases, norm weights, the gate scalar, per-channel scales and
    position-bias tables; weight decay on all other parameters."""
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (p.ndim <= 1 or name.endswith(".scale") or name in skip
                or "relative_position_bias_table" in name or "pos_embed" in name):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def accuracy_top1(logits, targets):
    return (logits.argmax(1) == targets).float().mean().item()


def mixup_cutmix(x, y, mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0):
    """Mixup or CutMix (chosen with probability 0.5 each)."""
    if random.random() > prob:
        return x, y, y, 1.0

    bs = x.size(0)
    indices = torch.randperm(bs, device=x.device)

    if random.random() < 0.5 and cutmix_alpha > 0:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        W, H = x.size(3), x.size(2)
        cut_rat = np.sqrt(1.0 - lam)
        cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
        cx, cy = np.random.randint(W), np.random.randint(H)
        x1, y1 = max(0, cx - cut_w // 2), max(0, cy - cut_h // 2)
        x2, y2 = min(W, cx + cut_w // 2), min(H, cy + cut_h // 2)
        x_mixed = x.clone()
        x_mixed[:, :, y1:y2, x1:x2] = x[indices, :, y1:y2, x1:x2]
        lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    else:
        lam = np.random.beta(mixup_alpha, mixup_alpha) if mixup_alpha > 0 else 1.0
        x_mixed = lam * x + (1 - lam) * x[indices]

    return x_mixed, y, y[indices], lam


def train_one_epoch(model, loader, optimizer, device, scaler, args):
    model.train()
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    total_loss, total_acc, n = 0., 0., 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        if args.use_mixup:
            x, y_a, y_b, lam = mixup_cutmix(x, y, args.mixup_alpha, args.cutmix_alpha)

        with autocast(enabled=args.amp):
            logits = model(x)
            if args.use_mixup and lam < 1.0:
                loss = lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b)
            else:
                loss = loss_fn(logits, y)

        if args.amp:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_top1(logits.detach(), y) * bs
        n += bs

    return total_loss / n, total_acc / n


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss, total_acc, n = 0., 0., 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        total_acc += accuracy_top1(logits, y) * bs
        n += bs

    return total_loss / n, total_acc / n


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_acc, best_state=None):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_val_acc': best_val_acc,
        'best_model_state_dict': best_state,
    }
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()
    atomic_torch_save(checkpoint, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    return checkpoint['epoch'], checkpoint['best_val_acc'], checkpoint.get('best_model_state_dict')


def parse_args():
    p = argparse.ArgumentParser(description="Train one TwistNet-2D benchmark run from scratch")

    p.add_argument("--data_dir", type=str, required=True, help="Path to dataset")
    p.add_argument("--dataset", type=str, required=True, choices=["dtd", "fmd", "cub200", "flowers102"])
    p.add_argument("--fold", type=int, default=1, help="DTD split (1-10) or FMD/CUB-200 fold (1-5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, required=True)

    p.add_argument("--recipe", type=str, default=None, help="Recipe name from configs/recipes.yaml")
    p.add_argument("--optimizer", type=str, default=None, choices=["sgd", "adamw"],
                   help="Explicit recipe instead of --recipe (requires --lr)")
    p.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--drop_path", type=float, default=None, help="Stochastic depth rate")
    p.add_argument("--min_lr", type=float, default=None)

    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--crop_scale_min", type=float, default=0.2)
    p.add_argument("--crop_scale_max", type=float, default=1.0)
    p.add_argument("--ra_n", type=int, default=2, help="RandAugment number of ops")
    p.add_argument("--ra_m", type=int, default=9, help="RandAugment magnitude")
    p.add_argument("--no_mixup", dest="use_mixup", action="store_false")
    p.add_argument("--mixup_alpha", type=float, default=0.8)
    p.add_argument("--cutmix_alpha", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--no_amp", dest="amp", action="store_false")

    p.add_argument("--skip_test", action="store_true", help="Do not evaluate the test partition (tuning)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--run_dir", type=str, default="runs")
    p.add_argument("--resume", action="store_true", help="Resume from <run>/checkpoint.pt")
    args = p.parse_args()

    if args.recipe:
        recipes = load_recipes()
        if args.recipe not in recipes:
            p.error(f"unknown recipe {args.recipe}; available: {', '.join(recipes)}")
        if args.optimizer or args.lr is not None:
            p.error("give either --recipe or --optimizer/--lr, not both")
        if any(getattr(args, k) is not None for k in ("weight_decay", "drop_path", "min_lr")):
            p.error("--recipe fixes weight_decay, drop_path and min_lr; use --optimizer/--lr to change them")
        r = recipes[args.recipe]
        args.optimizer, args.lr = r["optimizer"], float(r["lr"])
        for k in ("weight_decay", "drop_path", "min_lr"):
            setattr(args, k, float(r[k]))
    else:
        if not args.optimizer or args.lr is None:
            p.error("a recipe is required: --recipe NAME, or --optimizer and --lr")
        for k, v in FAMILY_DEFAULTS[args.optimizer].items():
            if getattr(args, k) is None:
                setattr(args, k, v)
        cfg = (args.optimizer, args.lr, args.weight_decay, args.drop_path, args.min_lr)
        same = [n for n, r in load_recipes().items()
                if (r["optimizer"], float(r["lr"]), float(r["weight_decay"]), float(r["drop_path"]),
                    float(r["min_lr"])) == cfg]
        args.recipe = same[0] if same else (f"{args.optimizer}_lr{args.lr:g}_wd{args.weight_decay:g}"
                                            f"_dp{args.drop_path:g}_minlr{args.min_lr:g}")
    return args


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    run_name = f"{args.dataset}_fold{args.fold}_{args.model}_{args.recipe}_seed{args.seed}"
    run_path = Path(args.run_dir) / run_name
    run_path.mkdir(parents=True, exist_ok=True)

    results_file = run_path / "results.json"
    checkpoint_path = run_path / "checkpoint.pt"
    if args.resume and not checkpoint_path.exists() and not results_file.exists():
        print(f"[RESUME] no checkpoint in {run_path}; starting from epoch 1")
    if results_file.exists() and not (args.resume and checkpoint_path.exists()):
        with open(results_file) as f:
            results = json.load(f)
        print(f"[SKIP] {run_name} already completed. "
              f"Best Val: {results.get('best_val_acc')}, Test: {results.get('test_acc')}")
        return

    with open(run_path / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Run: {run_name} | device {device} | {args.optimizer} lr {args.lr} wd {args.weight_decay} "
          f"drop_path {args.drop_path} | {args.epochs} epochs, batch {args.batch_size}")

    train_transform = build_train_transform(
        args.img_size, use_randaugment=True, ra_n=args.ra_n, ra_m=args.ra_m,
        crop_scale=(args.crop_scale_min, args.crop_scale_max))
    eval_transform = build_eval_transform(args.img_size)

    train_loader, val_loader, test_loader, num_classes = get_dataloaders(
        args.data_dir, args.dataset, args.fold, train_transform, eval_transform,
        args.batch_size, args.num_workers, args.seed
    )
    print(f"Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, "
          f"Test: {len(test_loader.dataset)}, Classes: {num_classes}")

    model = build_model(args.model, num_classes, drop_path=args.drop_path).to(device)
    print(f"Model: {args.model}, Params: {count_params(model)/1e6:.2f}M, "
          f"drop_path effective {model.drop_path_effective}")

    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                    weight_decay=args.weight_decay, nesterov=True)
    else:
        optimizer = torch.optim.AdamW(adamw_param_groups(model, args.weight_decay),
                                      lr=args.lr, betas=(0.9, 0.999))

    if args.warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=args.min_lr)
        scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[args.warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    scaler = GradScaler() if args.amp else None

    start_epoch = 1
    best_val_acc = 0.0
    log_file = run_path / "log.jsonl"
    best_state = None
    if args.resume and checkpoint_path.exists():
        start_epoch, best_val_acc, best_state = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler, device)
        # best.pt and log.jsonl are made consistent with the checkpoint.
        if best_state is not None:
            atomic_torch_save(best_state, run_path / "best.pt")
        if log_file.exists():
            kept = []
            for l in log_file.read_text().splitlines():
                try:
                    if json.loads(l)["epoch"] <= start_epoch:
                        kept.append(l)
                except (ValueError, KeyError):  # empty or partially written line
                    pass
            log_file.write_text("".join(l + "\n" for l in kept))
        start_epoch += 1
        print(f"[RESUME] Continuing from epoch {start_epoch}, best_val_acc: {best_val_acc:.4f}")
    else:
        log_file.write_text("")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        seed_epoch(args.seed, epoch, train_loader)
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, scaler, args)
        val_loss, val_acc = eval_one_epoch(model, val_loader, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        log = {"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": val_loss, "val_acc": val_acc, "epoch_time_s": elapsed}
        if hasattr(model, "get_gate_values"):
            gates = model.get_gate_values()
            if gates:
                log["gates"] = {k: round(v, 4) for k, v in list(gates.items())[:4]}
        with open(log_file, "a") as f:
            f.write(json.dumps(log) + "\n")

        print(f"Epoch {epoch:3d}/{args.epochs} | LR {lr:.5f} | Train {train_acc:.4f} | "
              f"Val {val_acc:.4f} | {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            atomic_torch_save(best_state, run_path / "best.pt")

        save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler, epoch,
                        best_val_acc, best_state)

    model.load_state_dict(torch.load(run_path / "best.pt"))
    if args.skip_test:
        test_acc = None
        print(f"Best Val: {best_val_acc:.4f}, Test: not evaluated (--skip_test)")
    else:
        _, test_acc = eval_one_epoch(model, test_loader, device)
        print(f"Best Val: {best_val_acc:.4f}, Test: {test_acc:.4f}")

    results = {
        "model": args.model,
        "dataset": args.dataset,
        "fold": args.fold,
        "seed": args.seed,
        "recipe": args.recipe,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "min_lr": args.min_lr,
        "drop_path": args.drop_path,
        "drop_path_effective": model.drop_path_effective,
        "batch_size": args.batch_size,
        "num_epochs": args.epochs,
        "params_M": count_params(model) / 1e6,
        "params_total_M": count_params(model, trainable_only=False) / 1e6,
        "git_commit": git_commit(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "wall_clock_s": time.time() - t_start,
    }
    atomic_json_dump(results, run_path / "results.json")

    if checkpoint_path.exists():
        checkpoint_path.unlink()


if __name__ == "__main__":
    main()
