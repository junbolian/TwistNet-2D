#!/usr/bin/env python3
"""
Launch the training runs of the paper by calling train.py.

    tune        8 models x 6 recipes on the first partition with seed 42 (fold 1), test not evaluated
    main        8 models x all runs of each benchmark, at the selected recipe
    components  7 TwistNet-18 variants x all runs, at TwistNet-18's selected recipe

Runs per benchmark: DTD splits 1-10 x seeds 42-44 (30); FMD and CUB-200 folds 1-5 x seeds 42-44
(15); Flowers-102 official split, seeds 42-56 (15).

    python scripts/run_sweeps.py tune --data dtd=data/dtd,fmd=data/fmd,cub200=data/cub200,flowers102=data/flowers102
    python scripts/make_tables.py --runs runs/tune --out results/tables --selected-out configs/selected_recipes.yaml
    python scripts/run_sweeps.py main --data ...
    python scripts/run_sweeps.py components --data ...

Runs go to runs/<phase>/<run_name>/. Completed runs are skipped, interrupted ones resumed. With
several GPUs, start one process per GPU with --shard k/n and CUDA_VISIBLE_DEVICES set.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import MODELS, TWISTNET_VARIANTS  # noqa: E402

BENCHMARKS = ["dtd", "fmd", "cub200", "flowers102"]
VARIANTS = [n for n in TWISTNET_VARIANTS if n != "twistnet18"]
RUN_PAIRS = {
    "dtd": [(f, s) for f in range(1, 11) for s in (42, 43, 44)],
    "fmd": [(f, s) for f in range(1, 6) for s in (42, 43, 44)],
    "cub200": [(f, s) for f in range(1, 6) for s in (42, 43, 44)],
    "flowers102": [(1, s) for s in range(42, 57)],
}


def jobs(phase, benchmarks, models):
    recipes = list(yaml.safe_load(open(ROOT / "configs" / "recipes.yaml")))
    out = []
    if phase == "tune":
        for b in benchmarks:
            for m in models or MODELS:
                for r in recipes:
                    out.append((b, 1, 42, m, r, True))
        return out
    selected = yaml.safe_load(open(ROOT / "configs" / "selected_recipes.yaml"))
    for b in benchmarks:
        for m in models or (MODELS if phase == "main" else VARIANTS):
            recipe = selected["twistnet18" if phase == "components" else m][b]
            for f, s in RUN_PAIRS[b]:
                out.append((b, f, s, m, recipe, False))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["tune", "main", "components"])
    ap.add_argument("--data", required=True, help="comma list benchmark=path")
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--models", default="", help="optional comma list to restrict the models")
    ap.add_argument("--run_root", default="runs")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shard", default="0/1", help="k/n: run the jobs with index mod n == k")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    data = dict(kv.split("=", 1) for kv in a.data.split(",") if kv)
    benchmarks = [b for b in a.benchmarks.split(",") if b]
    models = [m for m in a.models.split(",") if m]
    k, n = (int(x) for x in a.shard.split("/"))
    allowed = VARIANTS if a.phase == "components" else MODELS
    if not 0 <= k < n:
        ap.error(f"--shard {a.shard}: need 0 <= k < n")
    if [b for b in benchmarks if b not in BENCHMARKS or b not in data]:
        ap.error(f"--data must give a path for every benchmark in {benchmarks}")
    if [m for m in models if m not in allowed]:
        ap.error(f"--models for phase {a.phase} must be among {allowed}")
    todo = [j for i, j in enumerate(jobs(a.phase, benchmarks, models)) if i % n == k]
    run_dir = Path(a.run_root) / a.phase
    print(f"{a.phase}: {len(todo)} runs in shard {k}/{n}")

    failed = 0
    for b, f, s, m, recipe, skip_test in todo:
        name = f"{b}_fold{f}_{m}_{recipe}_seed{s}"
        if (run_dir / name / "results.json").exists():
            continue
        cmd = [sys.executable, str(ROOT / "train.py"), "--data_dir", data[b], "--dataset", b,
               "--fold", str(f), "--seed", str(s), "--model", m, "--recipe", recipe,
               "--run_dir", str(run_dir), "--num_workers", str(a.num_workers)]
        if skip_test:
            cmd.append("--skip_test")
        if (run_dir / name / "checkpoint.pt").exists():
            cmd.append("--resume")
        print(" ".join(cmd))
        if not a.dry_run and subprocess.run(cmd).returncode != 0:
            failed += 1
            print(f"[FAILED] {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
