#!/usr/bin/env python3
"""
Controls of the paper beyond the main comparison and the component analysis.

    tune         ResNet-18 with unit batch-normalization scales (model twistnet18_nobranch) on
                 the six-recipe grid: 4 benchmarks x 6 recipes, first partition, seed 42, no test
    select       selected recipe per benchmark from these tuning runs (rule of make_tables.py)
    main         all runs of a benchmark at the selected recipe, only where that recipe differs
                 from the one of TwistNet-18 (otherwise the component runs of
                 twistnet18_nobranch are the runs)
    components   twistnet18_dirkernel and twistnet18_smallproj at the recipe of TwistNet-18
                 (default benchmark: Flowers-102, as in the paper)

Run from the repository root:

    python scripts/run_controls.py tune --data dtd=data/dtd,fmd=data/fmd,cub200=data/cub200,flowers102=data/flowers102
    python scripts/run_controls.py select
    python scripts/run_controls.py main --data ...
    python scripts/run_controls.py components --data flowers102=data/flowers102

Runs go to runs/unitbn_tune, runs/unitbn_main and runs/init_components. Completed runs are
skipped and interrupted ones resumed. With several GPUs, start one process per GPU with
CUDA_VISIBLE_DEVICES and --shard k/n.
"""
import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BENCHMARKS = ["dtd", "fmd", "cub200", "flowers102"]
RECIPES = ["sgd_lr0.025", "sgd_lr0.05", "sgd_lr0.1", "adamw_lr2.5e-4", "adamw_lr5e-4", "adamw_lr1e-3"]
# tie rule of scripts/make_tables.py: earliest recipe in this order wins an exact tie
SELECTION_ORDER = ["sgd_lr0.05", "sgd_lr0.025", "sgd_lr0.1", "adamw_lr2.5e-4", "adamw_lr5e-4",
                   "adamw_lr1e-3"]
RUN_PAIRS = {
    "dtd": [(f, s) for f in range(1, 11) for s in (42, 43, 44)],
    "fmd": [(f, s) for f in range(1, 6) for s in (42, 43, 44)],
    "cub200": [(f, s) for f in range(1, 6) for s in (42, 43, 44)],
    "flowers102": [(1, s) for s in range(42, 57)],
}
TUNED = "twistnet18_nobranch"
NEW_VARIANTS = ["twistnet18_dirkernel", "twistnet18_smallproj"]
SELECTED_UNITBN = ROOT / "configs" / "selected_recipes_unitbn.yaml"
RUN_DIRS = {"tune": "unitbn_tune", "main": "unitbn_main", "components": "init_components"}


def run_name(b, f, s, m, r):
    return f"{b}_fold{f}_{m}_{r}_seed{s}"


def selected_twistnet():
    return yaml.safe_load(open(ROOT / "configs" / "selected_recipes.yaml"))["twistnet18"]


def jobs(phase, benchmarks):
    out = []
    if phase == "tune":
        for b in benchmarks:
            for r in RECIPES:
                out.append((b, 1, 42, TUNED, r, True))
    elif phase == "components":
        tw = selected_twistnet()
        for b in benchmarks:
            for m in NEW_VARIANTS:
                for f, s in RUN_PAIRS[b]:
                    out.append((b, f, s, m, tw[b], False))
    elif phase == "main":
        if not SELECTED_UNITBN.exists():
            sys.exit("run `python scripts/run_controls.py select` first")
        sel = yaml.safe_load(open(SELECTED_UNITBN))[TUNED]
        tw = selected_twistnet()
        for b in benchmarks:
            if sel[b] == tw[b]:
                print(f"main/{b}: selected recipe {sel[b]} equals that of TwistNet-18; the existing "
                      f"runs/components runs of {TUNED} are the runs, nothing to train")
                continue
            for f, s in RUN_PAIRS[b]:
                out.append((b, f, s, TUNED, sel[b], False))
    return out


def launch(phase, a):
    data = dict(kv.split("=", 1) for kv in a.data.split(",") if kv)
    benchmarks = [b for b in a.benchmarks.split(",") if b]
    missing = [b for b in benchmarks if b not in data]
    if missing:
        sys.exit(f"--data has no path for {missing}")
    from models import TWISTNET_VARIANTS
    if phase == "components" and not all(m in TWISTNET_VARIANTS for m in NEW_VARIANTS):
        sys.exit("models.py lacks twistnet18_dirkernel / twistnet18_smallproj")
    k, n = (int(x) for x in a.shard.split("/"))
    todo = [j for i, j in enumerate(jobs(phase, benchmarks)) if i % n == k]
    run_dir = Path(a.run_root) / RUN_DIRS[phase]
    print(f"{phase}: {len(todo)} runs in shard {k}/{n} -> {run_dir}")
    failed = 0
    for b, f, s, m, r, skip_test in todo:
        name = run_name(b, f, s, m, r)
        if (run_dir / name / "results.json").exists():
            continue
        cmd = [sys.executable, str(ROOT / "train.py"), "--data_dir", data[b], "--dataset", b,
               "--fold", str(f), "--seed", str(s), "--model", m, "--recipe", r,
               "--run_dir", str(run_dir), "--num_workers", str(a.num_workers)]
        if skip_test:
            cmd.append("--skip_test")
        if (run_dir / name / "checkpoint.pt").exists():
            cmd.append("--resume")
        print(" ".join(cmd), flush=True)
        if not a.dry_run and subprocess.run(cmd).returncode != 0:
            failed += 1
            print(f"[FAILED] {name}")
    if failed:
        sys.exit(f"{failed} runs failed; rerun the same command to retry them")


def select(a):
    rows = {}
    for f in glob.glob(str(Path(a.run_root) / RUN_DIRS["tune"] / "*" / "results.json")):
        r = json.load(open(f))
        if r["model"] != TUNED:
            continue
        if r.get("test_acc") is not None:
            sys.exit(f"tuning run {f} evaluated the test partition")
        rows[(r["dataset"], r["recipe"])] = r["best_val_acc"]
    miss = [(b, t) for b in BENCHMARKS for t in RECIPES if (b, t) not in rows]
    if miss:
        sys.exit(f"{len(miss)} tuning runs missing, e.g. {miss[:3]}")
    tw = selected_twistnet()
    sel = {}
    print(f"{'benchmark':12s}" + "".join(f"{t:>16s}" for t in RECIPES) + "   selected  (TwistNet-18)")
    for b in BENCHMARKS:
        best, bv = None, -1.0
        for t in SELECTION_ORDER:
            if rows[(b, t)] > bv:
                best, bv = t, rows[(b, t)]
        sel[b] = best
        print(f"{b:12s}" + "".join(f"{100 * rows[(b, t)]:16.2f}" for t in RECIPES) + f"   {best}  ({tw[b]})")
    with open(SELECTED_UNITBN, "w") as fh:
        fh.write("# Selected recipe of ResNet-18 with unit batch-normalization scales (twistnet18_nobranch),\n"
                 "# same rule as configs/selected_recipes.yaml. Written by scripts/run_controls.py select.\n")
        yaml.safe_dump({TUNED: sel}, fh, sort_keys=False)
    need = [b for b in BENCHMARKS if sel[b] != tw[b]]
    n = sum(len(RUN_PAIRS[b]) for b in need)
    print(f"\nwritten {SELECTED_UNITBN}\nmain runs to train: {n} ({', '.join(need) if need else 'none'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["tune", "select", "main", "components"])
    ap.add_argument("--data", default="", help="comma list benchmark=path")
    ap.add_argument("--benchmarks", default="",
                    help="comma list; default: all four, or flowers102 for components")
    ap.add_argument("--run_root", default="runs")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="k/n: run the jobs with index mod n == k")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if not a.benchmarks:
        a.benchmarks = "flowers102" if a.phase == "components" else ",".join(BENCHMARKS)
    if a.phase == "select":
        select(a)
    else:
        launch(a.phase, a)


if __name__ == "__main__":
    main()
