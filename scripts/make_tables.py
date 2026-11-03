#!/usr/bin/env python3
"""Regenerate every table and run-level number of the paper from the per-run records.

Inputs (--runs, repeatable):
  * a directory holding run folders  <phase>/<run_name>/{results.json,log.jsonl}, searched
    recursively; phase is tune, main or components (as written by scripts/run_sweeps.py); or
  * results/runs.csv as written by this script.

Outputs (--out):
  runs.csv                    one row per run (written when --runs points at run folders)
  tables.md                   all tables in Markdown (--markdown also prints them)
  paired_differences.csv      TwistNet-18 minus each parameter-matched baseline, per run
  component_differences.csv   variant minus TwistNet-18, per run
--selected-out FILE writes the selected recipe per (model, benchmark) from the tuning runs;
with tuning runs only, the script stops after writing it.

With --check-against PAPER_DIR every number in the tables and the run-level facts quoted in
the text is compared with paper.tex and Supplementary_Material.tex; the comparison is written
to --check-out (default <out>/NUMBER_CHECK.md) and the exit code is 1 on any mismatch.

  python scripts/make_tables.py --runs results/runs.csv --out results/tables --markdown
  python scripts/make_tables.py --runs runs --out results/tables --selected-out configs/selected_recipes.yaml
"""
import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

BENCHMARKS = ["dtd", "fmd", "cub200", "flowers102"]
BENCH_LABEL = {"dtd": "DTD", "fmd": "FMD", "cub200": "CUB-200", "flowers102": "Flowers-102"}
RUN_COUNT = {"dtd": 30, "fmd": 15, "cub200": 15, "flowers102": 15}

MODELS = ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5",
          "twistnet18", "convnext_tiny", "swin_tiny"]
MODEL_LABEL = {"resnet18": "ResNet-18", "seresnet18": "SE-ResNet-18",
               "convnextv2_nano": "ConvNeXtV2-Nano", "fastvit_sa12": "FastViT-SA12",
               "repvit_m1_5": "RepViT-M1.5", "twistnet18": "TwistNet-18",
               "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny"}
PARAM_MATCHED = ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5"]

# Component variants in table order. The second name is the one recorded by the runs.
VARIANTS = [
    ("twistnet18_additive", "twistnet18_fo_sum", "Additive pairing"),
    ("twistnet18_mix1x1", "twistnet18_fo_mlp", "Learned mixing, 1x1 convolution"),
    ("twistnet18_identity", "twistnet18_no_spiral", "Same position (identity)"),
    ("twistnet18_frozenshift", "twistnet18_fixedshift", "Frozen one-pixel shift"),
    ("twistnet18_directional", "twistnet18_dirinit", "Directional kernels, small projection"),
    ("twistnet18_noais", "twistnet18_no_ais", "Without AIS"),
    ("twistnet18_nobranch", "twistnet18_first_order", "Without branch (backbone only)"),
]
RECORDED_TO_NAME = {old: new for new, old, _ in VARIANTS}
VARIANT_LABEL = {new: label for new, _, label in VARIANTS}

# Recipe order of Table S2. Ties in validation accuracy go to the earliest recipe in
# SELECTION_ORDER, which lists the SGD recipes first.
RECIPES = ["sgd_lr0.025", "sgd_lr0.05", "sgd_lr0.1", "adamw_lr2.5e-4", "adamw_lr5e-4", "adamw_lr1e-3"]
SELECTION_ORDER = ["sgd_lr0.05", "sgd_lr0.025", "sgd_lr0.1", "adamw_lr2.5e-4", "adamw_lr5e-4",
                   "adamw_lr1e-3"]
RECIPE_LABEL = {"sgd_lr0.025": "SGD, 0.025", "sgd_lr0.05": "SGD, 0.05", "sgd_lr0.1": "SGD, 0.1",
                "adamw_lr2.5e-4": "AdamW, 2.5e-4", "adamw_lr5e-4": "AdamW, 5e-4",
                "adamw_lr1e-3": "AdamW, 1e-3"}

CSV_FIELDS = ["phase", "benchmark", "model", "recipe", "fold", "seed", "best_epoch",
              "best_val_acc", "test_acc", "params_total", "run_name"]
PHASES = ["tune", "main", "components"]
# Phase folder names of the original runs: abl and extra hold component-variant runs; edge holds
# validation-only runs one learning-rate step outside the grid, not used by any table.
PHASE_ALIAS = {"abl": "components", "extra": "components"}


# =============================================================================
# Reading run records
# =============================================================================

def read_run_dir(root: Path):
    rows = []
    for f in sorted(root.rglob("results.json")):
        phase = PHASE_ALIAS.get(f.parent.parent.name, f.parent.parent.name)
        if phase not in PHASES:
            continue
        r = json.loads(f.read_text())
        log = [json.loads(l) for l in (f.parent / "log.jsonl").read_text().splitlines() if l.strip()]
        vals = [e["val_acc"] for e in log]
        best = max(vals)
        if not math.isclose(best, r["best_val_acc"], rel_tol=0, abs_tol=1e-12):
            raise SystemExit(f"{f}: best_val_acc {r['best_val_acc']} != max val_acc in log {best}")
        if len(log) != r.get("num_epochs", len(log)):
            raise SystemExit(f"{f}: log has {len(log)} epochs, results.json says {r['num_epochs']}")
        rows.append({
            "phase": phase,
            "benchmark": r["dataset"],
            "model": RECORDED_TO_NAME.get(r["model"], r["model"]),
            "recipe": r.get("recipe", r.get("tag")),
            "seed": int(r["seed"]),
            "fold": int(r["fold"]),
            "best_epoch": vals.index(best) + 1,     # train.py keeps the first epoch reaching the max
            "best_val_acc": r["best_val_acc"],
            "test_acc": r["test_acc"],
            "params_total": round(r["params_total_M"] * 1e6) if "params_total_M" in r else None,
            "git_commit": r.get("git_commit"),
            "run_name": f.parent.name,
        })
    return rows


def read_runs_csv(path: Path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "fold", "best_epoch"):
                r[k] = int(r[k])
            for k in ("best_val_acc", "test_acc"):
                r[k] = float(r[k]) if r[k] != "" else None
            rows.append(r)
    return rows


def load_runs(sources):
    rows = []
    for s in sources:
        p = Path(s)
        rows += read_runs_csv(p) if p.is_file() else read_run_dir(p)
    keys = [(r["phase"], r["run_name"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("duplicate run records in the inputs")
    return rows


# =============================================================================
# Statistics
# =============================================================================

def pct(x):
    return 100.0 * x


def test_by_run(rows, phases, benchmark, model):
    out = {}
    for r in rows:
        if r["phase"] in phases and r["benchmark"] == benchmark and r["model"] == model:
            key = (r["fold"], r["seed"])
            if key in out:
                raise SystemExit(f"two runs for {benchmark} {model} {key}")
            out[key] = pct(r["test_acc"])
    return out


def mean_sd(values):
    values = list(values)
    return st.mean(values), st.stdev(values)


def paired(a, b):
    keys = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise SystemExit("paired comparison over unequal run sets")
    d = [a[k] - b[k] for k in keys]
    eps = 1e-9
    return {"n": len(d), "mean": st.mean(d), "sd": st.stdev(d), "min": min(d), "max": max(d),
            "higher": sum(x > eps for x in d), "lower": sum(x < -eps for x in d),
            "equal": sum(abs(x) <= eps for x in d), "diffs": dict(zip(keys, d))}


def ranks(values: dict):
    """Rank 1 = highest value; ties share the mean of their ranks."""
    order = sorted(values, key=lambda k: -values[k])
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = (i + j) / 2 + 1
        i = j + 1
    return out


def select(rows):
    """Tuning accuracies and the selected recipe per (benchmark, model)."""
    tune = {}
    for r in rows:
        if r["phase"] == "tune":
            if r["test_acc"] is not None:
                raise SystemExit(f"tuning run {r['run_name']} evaluated the test partition")
            if (r["fold"], r["seed"]) != (1, 42):
                raise SystemExit(f"tuning run {r['run_name']} is not on fold 1 with seed 42")
            tune[(r["benchmark"], r["model"], r["recipe"])] = pct(r["best_val_acc"])
    missing = [(b, m, t) for b in BENCHMARKS for m in MODELS for t in RECIPES if (b, m, t) not in tune]
    if missing:
        raise SystemExit(f"{len(missing)} tuning runs missing, e.g. {missing[:3]}")
    selected = {}
    for b in BENCHMARKS:
        for m in MODELS:
            best_tag, best_val = None, -1.0
            for tag in SELECTION_ORDER:
                v = tune[(b, m, tag)]
                if v > best_val + 1e-9:
                    best_tag, best_val = tag, v
            selected[(b, m)] = best_tag
    return tune, selected


def write_selected(selected, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write("# Selected recipe per (model, benchmark): highest validation accuracy over the six\n"
                "# recipes on the first partition with seed 42; ties go to SGD.\n"
                "# Generated by scripts/make_tables.py from the tuning runs. Do not edit by hand.\n")
        for m in MODELS:
            f.write(f"{m}:\n")
            for b in BENCHMARKS:
                f.write(f"  {b}: {selected[(b, m)]}\n")


def compute(rows):
    T = {}
    T["tune"], T["selected"] = select(rows)
    selected = T["selected"]
    for r in rows:
        if r["phase"] in ("main", "components"):
            m = "twistnet18" if r["phase"] != "main" else r["model"]
            if r["recipe"] != selected[(r["benchmark"], m)]:
                raise SystemExit(f"{r['run_name']}: recipe {r['recipe']} is not the selected one")

    main = {}
    for b in BENCHMARKS:
        for m in MODELS:
            acc = test_by_run(rows, ("main",), b, m)
            if len(acc) != RUN_COUNT[b]:
                raise SystemExit(f"main {b} {m}: {len(acc)} runs, expected {RUN_COUNT[b]}")
            main[(b, m)] = acc
    T["main_runs"] = main
    T["main"] = {k: mean_sd(v.values()) for k, v in main.items()}
    T["avg_acc"] = {m: st.mean(T["main"][(b, m)][0] for b in BENCHMARKS) for m in MODELS}
    bench_rank = {b: ranks({m: T["main"][(b, m)][0] for m in MODELS}) for b in BENCHMARKS}
    T["bench_rank"] = bench_rank
    T["avg_rank"] = {m: st.mean(bench_rank[b][m] for b in BENCHMARKS) for m in MODELS}
    T["paired_main"] = {(b, m): paired(main[(b, "twistnet18")], main[(b, m)])
                        for b in BENCHMARKS for m in MODELS if m != "twistnet18"}

    comp = {}
    for b in BENCHMARKS:
        comp[(b, "twistnet18")] = main[(b, "twistnet18")]
        for name, _, _ in VARIANTS:
            acc = test_by_run(rows, ("components",), b, name)
            if len(acc) != RUN_COUNT[b]:
                raise SystemExit(f"component {b} {name}: {len(acc)} runs, expected {RUN_COUNT[b]}")
            comp[(b, name)] = acc
    T["comp_runs"] = comp
    T["comp"] = {k: mean_sd(v.values()) for k, v in comp.items()}
    names = ["twistnet18"] + [v[0] for v in VARIANTS]
    T["comp_avg"] = {n: st.mean(T["comp"][(b, n)][0] for b in BENCHMARKS) for n in names}
    T["paired_comp"] = {(b, n): paired(comp[(b, n)], comp[(b, "twistnet18")])
                        for b in BENCHMARKS for n, _, _ in VARIANTS}
    T["between"] = {}
    for b in BENCHMARKS:
        for a_, b_ in [("twistnet18_noais", "twistnet18_nobranch"),
                       ("twistnet18_frozenshift", "twistnet18_identity"),
                       ("twistnet18", "twistnet18_identity")]:
            T["between"][(b, a_, b_)] = paired(comp[(b, a_)], comp[(b, b_)])

    params = {}
    for r in rows:
        if r["phase"] in ("main", "components") and r["benchmark"] == "dtd" and r.get("params_total"):
            params.setdefault(r["model"], set()).add(int(float(r["params_total"])))
    T["params"] = {k: v.pop() for k, v in params.items() if len(v) == 1}
    return T


# =============================================================================
# Writing outputs
# =============================================================================

def f1(x):
    return f"{x:.1f}"


def write_runs_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (PHASES.index(r["phase"]), r["benchmark"], r["model"],
                                       r["recipe"], r["fold"], r["seed"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in CSV_FIELDS})


def write_outputs(T, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for fname, items in [("paired_differences.csv",
                          [((b, m), T["paired_main"][(b, m)]) for b in BENCHMARKS for m in PARAM_MATCHED]),
                         ("component_differences.csv",
                          [((b, n), T["paired_comp"][(b, n)]) for b in BENCHMARKS for n, _, _ in VARIANTS])]:
        with open(out / fname, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["benchmark", "model", "fold", "seed", "difference"])
            for (b, m), p in items:
                for (fold, seed), d in p["diffs"].items():
                    w.writerow([b, m, fold, seed, f"{d:.4f}"])

    md = markdown(T)
    with open(out / "tables.md", "w", encoding="utf8", newline="\n") as f:
        f.write(md)
    return md


def markdown(T):
    L = ["### Main results", "",
         "Mean test accuracy (%) ± one standard deviation over 30 runs (DTD) and 15 runs (other "
         "benchmarks). Average rank over all eight models; lower is better.", "",
         "| Model | Params | DTD | FMD | CUB-200 | Flowers-102 | Avg. Acc. | Avg. Rank |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        cells = [f"{f1(T['main'][(b, m)][0])} ± {f1(T['main'][(b, m)][1])}" for b in BENCHMARKS]
        p = T["params"].get(m)
        name = f"**{MODEL_LABEL[m]}**" if m == "twistnet18" else MODEL_LABEL[m]
        L.append(f"| {name} | {p / 1e6:.2f}M | " if p else f"| {name} | | ")
        L[-1] += " | ".join(cells) + f" | {T['avg_acc'][m]:.2f} | {T['avg_rank'][m]:.2f} |"
    L += ["", "### Selected recipes", "",
          "| Model | DTD | FMD | CUB-200 | Flowers-102 |", "|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {MODEL_LABEL[m]} | " + " | ".join(RECIPE_LABEL[T["selected"][(b, m)]] for b in BENCHMARKS) + " |")
    L += ["", "### Component analysis", "",
          "Each variant changes one component of TwistNet-18 and is trained with TwistNet-18's selected "
          "recipe on the same runs. Mean test accuracy (%) ± one standard deviation.", "",
          "| Variant | Params | DTD | FMD | CUB-200 | Flowers-102 | Avg. |", "|---|---|---|---|---|---|---|"]
    for n in ["twistnet18"] + [v[0] for v in VARIANTS]:
        label = "TwistNet-18 (product pairing)" if n == "twistnet18" else VARIANT_LABEL[n]
        p = T["params"].get(n)
        cells = [f"{f1(T['comp'][(b, n)][0])} ± {f1(T['comp'][(b, n)][1])}" for b in BENCHMARKS]
        L.append(f"| {label} | {p / 1e6:.2f}M | " if p else f"| {label} | | ")
        L[-1] += " | ".join(cells) + f" | {T['comp_avg'][n]:.2f} |"
    L += ["", "### Validation accuracy of every recipe (fold 1, seed 42)", "",
          "| Benchmark | Model | " + " | ".join(RECIPE_LABEL[t] for t in RECIPES) + " |",
          "|---|---|" + "---|" * len(RECIPES)]
    for b in BENCHMARKS:
        for m in MODELS:
            cells = []
            for t in RECIPES:
                v = f1(T["tune"][(b, m, t)])
                cells.append(f"**{v}**" if T["selected"][(b, m)] == t else v)
            L.append(f"| {BENCH_LABEL[b]} | {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")
    L += ["", "### Paired differences of the component analysis (variant minus TwistNet-18)", "",
          "| Variant | " + " | ".join(f"{BENCH_LABEL[b]} mean | SD | H/L/E" for b in BENCHMARKS) + " |",
          "|---|" + "---|---|---|" * len(BENCHMARKS)]
    for n, _, label in VARIANTS:
        cells = []
        for b in BENCHMARKS:
            p = T["paired_comp"][(b, n)]
            cells += [f"{p['mean']:+.2f}", f"{p['sd']:.2f}", f"{p['higher']}/{p['lower']}/{p['equal']}"]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


# =============================================================================
# Comparison with the paper source
# =============================================================================

MODEL_ROW = [("SE-ResNet-18", "seresnet18"), ("ResNet-18", "resnet18"),
             ("ConvNeXtV2-Nano", "convnextv2_nano"), ("FastViT-SA12", "fastvit_sa12"),
             ("RepViT-M1.5", "repvit_m1_5"), ("TwistNet", "twistnet18"),
             ("ConvNeXt-Tiny", "convnext_tiny"), ("Swin-Tiny", "swin_tiny")]
VARIANT_ROW = [("Additive pairing", "twistnet18_additive"), ("Learned mixing", "twistnet18_mix1x1"),
               ("Same position", "twistnet18_identity"), ("Frozen one-pixel shift", "twistnet18_frozenshift"),
               ("Directional kernels", "twistnet18_directional"), ("Without AIS", "twistnet18_noais"),
               ("Without branch", "twistnet18_nobranch"), ("product pairing", "twistnet18")]
PM = re.compile(r"([0-9]+\.[0-9]+)\$\\pm\$([0-9]+\.[0-9]+)")


def row_key(line, table):
    for label, key in table:
        if label in line.split("&")[0]:
            return key
    return None


def table_body(tex, label):
    i = tex.index(f"\\label{{{label}}}")
    j = tex.index("\\bottomrule", i)
    return tex[i:j]


def recipe_tag(cell):
    c = re.sub(r"[\s${}]", "", cell).replace("\\times", "x")
    opt = "sgd" if c.startswith("SGD") else "adamw"
    num = c.split(",", 1)[1]
    m = re.fullmatch(r"(?:([0-9.]+)x)?10\^(-?[0-9]+)", num)
    v = float(m.group(1) or 1) * 10 ** int(m.group(2)) if m else float(num)
    for tag in RECIPES:
        if tag.startswith(opt) and math.isclose(float(tag.split("lr")[1]), v):
            return tag
    raise ValueError(cell)


class Checker:
    def __init__(self):
        self.items = []

    def num(self, what, paper, value):
        """paper: the number as printed; value: regenerated. MATCH if the regenerated value
        rounds to the printed one at the printed precision."""
        paper = paper.strip().replace("+", "")
        d = len(paper.split(".")[1]) if "." in paper else 0
        ok = abs(value - float(paper)) <= 0.5 * 10 ** -d + 1e-9
        self.items.append((what, paper, f"{value:.{d + 2}f}", ok))

    def eq(self, what, paper, value):
        self.items.append((what, str(paper), str(value), str(paper) == str(value)))

    def fact(self, what, holds, detail):
        self.items.append((what, "stated in text", detail, bool(holds)))


def check(T, paper_dir: Path, check_out: Path):
    tex = (paper_dir / "paper.tex").read_text(encoding="utf8")
    sup = (paper_dir / "Supplementary_Material.tex").read_text(encoding="utf8")
    C = Checker()

    # Table 2: selected recipes
    seen = set()
    for line in table_body(tex, "tab:recipes").splitlines():
        m = row_key(line, MODEL_ROW)
        if m and line.count("&") == 4:
            seen.add(m)
            for b, cell in zip(BENCHMARKS, line.rstrip("\\ ").split("&")[1:]):
                C.eq(f"Selected recipe {MODEL_LABEL[m]} {BENCH_LABEL[b]}", recipe_tag(cell), T["selected"][(b, m)])
    C.fact("Selected-recipe table has all 8 models", len(seen) == 8, f"{len(seen)} rows parsed")

    # Table 3: main results
    seen = set()
    for line in table_body(tex, "tab:main").splitlines():
        m = row_key(line, MODEL_ROW)
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if not m or len(cells) != 9:
            continue
        seen.add(m)
        lab = MODEL_LABEL[m]
        C.num(f"Main {lab} params (M)", cells[1].rstrip("M"), T["params"][m] / 1e6)
        for b, cell in zip(BENCHMARKS, cells[3:7]):
            mu, sd = PM.search(cell).groups()
            C.num(f"Main {lab} {BENCH_LABEL[b]} mean", mu, T["main"][(b, m)][0])
            C.num(f"Main {lab} {BENCH_LABEL[b]} SD", sd, T["main"][(b, m)][1])
        C.num(f"Main {lab} avg acc", re.sub(r"[^0-9.]", "", cells[7]), T["avg_acc"][m])
        C.num(f"Main {lab} avg rank", re.sub(r"[^0-9.]", "", cells[8]), T["avg_rank"][m])
    C.fact("Main table has all 8 models", len(seen) == 8, f"{len(seen)} rows parsed")
    C.fact("Main caption: 30 runs on DTD and 15 on each other benchmark",
           "30 runs on DTD and 15 on each other benchmark" in tex
           and all(len(T["main_runs"][(b, m)]) == RUN_COUNT[b] for b in BENCHMARKS for m in MODELS),
           "run counts 30/15/15/15 for every model")

    # Table 4: component analysis
    seen = set()
    for line in table_body(tex, "tab:ablation").splitlines():
        n = row_key(line, VARIANT_ROW)
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if not n or len(cells) != 7:
            continue
        seen.add(n)
        lab = VARIANT_LABEL.get(n, "TwistNet-18")
        C.num(f"Component {lab} params (M)", cells[1].rstrip("M"), T["params"][n] / 1e6)
        for b, cell in zip(BENCHMARKS, cells[2:6]):
            mu, sd = PM.search(cell).groups()
            C.num(f"Component {lab} {BENCH_LABEL[b]} mean", mu, T["comp"][(b, n)][0])
            C.num(f"Component {lab} {BENCH_LABEL[b]} SD", sd, T["comp"][(b, n)][1])
        C.num(f"Component {lab} avg", cells[6], T["comp_avg"][n])
    C.fact("Component table has all 8 rows", len(seen) == 8, f"{len(seen)} rows parsed")

    # Table S2: validation accuracy of every recipe
    bench, n_cells = None, 0
    for line in table_body(sup, "tab:tuning").splitlines():
        hdr = re.search(r"\\textit\{([^}]*)\}", line)
        if hdr and hdr.group(1) in BENCH_LABEL.values():
            bench = {v: k for k, v in BENCH_LABEL.items()}[hdr.group(1)]
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        m = row_key(line.replace("TwistNet-2D-18", "TwistNet"), MODEL_ROW)
        if not m or len(cells) != 7 or bench is None:
            continue
        for tag, cell in zip(RECIPES, cells[1:]):
            n_cells += 1
            C.num(f"S2 {BENCH_LABEL[bench]} {MODEL_LABEL[m]} {tag}", re.sub(r"[^0-9.]", "", cell),
                  T["tune"][(bench, m, tag)])
            if "textbf" in cell:
                C.eq(f"S2 bold = selected, {BENCH_LABEL[bench]} {MODEL_LABEL[m]}", tag, T["selected"][(bench, m)])
    C.fact("Table S2 holds 192 validation accuracies", n_cells == 192, f"{n_cells} cells parsed")

    # Table S3: paired differences of the component analysis
    n_rows = 0
    for line in table_body(sup, "tab:paired").splitlines():
        n = row_key(line, VARIANT_ROW)
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if not n or len(cells) != 13:
            continue
        n_rows += 1
        lab = VARIANT_LABEL[n]
        for i, b in enumerate(BENCHMARKS):
            mu, sd, hle = cells[1 + 3 * i: 4 + 3 * i]
            p = T["paired_comp"][(b, n)]
            C.num(f"S3 {lab} {BENCH_LABEL[b]} mean diff", re.sub(r"[^0-9.+-]", "", mu), p["mean"])
            C.num(f"S3 {lab} {BENCH_LABEL[b]} SD diff", sd, p["sd"])
            C.eq(f"S3 {lab} {BENCH_LABEL[b]} H/L/E", hle, f"{p['higher']}/{p['lower']}/{p['equal']}")
    C.fact("Table S3 has 7 variant rows", n_rows == 7, f"{n_rows} rows parsed")

    # Run-level facts and numbers quoted in the text
    pm = T["paired_main"]
    pc = T["paired_comp"]
    mn = {k: v[0] for k, v in T["main"].items()}
    cm = {k: v[0] for k, v in T["comp"].items()}
    C.fact("TwistNet-18 above ResNet-18 in all 30 DTD, 15 CUB-200 and 15 Flowers-102 runs",
           all(pm[(b, "resnet18")]["higher"] == RUN_COUNT[b] for b in ("dtd", "cub200", "flowers102")),
           ", ".join(f"{BENCH_LABEL[b]} {pm[(b, 'resnet18')]['higher']}/{RUN_COUNT[b]}" for b in BENCHMARKS))
    C.num("Text: CUB-200 lead over FastViT-SA12 (6.8 points)", "6.8", mn[("cub200", "twistnet18")] - mn[("cub200", "fastvit_sa12")])
    C.fact("Text: TwistNet-18 leads FastViT-SA12 on DTD", mn[("dtd", "twistnet18")] > mn[("dtd", "fastvit_sa12")],
           f"{mn[('dtd', 'twistnet18')]:.2f} vs {mn[('dtd', 'fastvit_sa12')]:.2f}")
    C.num("Text/abstract: directional variant gain on Flowers-102 (1.96)", "1.96", pc[("flowers102", "twistnet18_directional")]["mean"])
    C.fact("Text/abstract: directional variant gains in each of the 15 Flowers-102 runs",
           pc[("flowers102", "twistnet18_directional")]["higher"] == 15,
           f"{pc[('flowers102', 'twistnet18_directional')]['higher']}/15")
    C.num("Text: best mean rank 1.50", "1.50", T["avg_rank"]["twistnet18"])
    C.num("Text: FastViT-SA12 mean rank 2.25", "2.25", T["avg_rank"]["fastvit_sa12"])
    C.fact("Text: TwistNet-18 has the best average rank", min(T["avg_rank"], key=T["avg_rank"].get) == "twistnet18",
           str({m: T["avg_rank"][m] for m in MODELS}))
    first = {b: max(PARAM_MATCHED + ["twistnet18"], key=lambda m: mn[(b, m)]) for b in BENCHMARKS}
    C.fact("Text: most accurate parameter-matched model on DTD and CUB-200, second on FMD and Flowers-102",
           first["dtd"] == first["cub200"] == "twistnet18"
           and all(sorted(PARAM_MATCHED + ["twistnet18"], key=lambda m: -mn[(b, m)])[1] == "twistnet18"
                   for b in ("fmd", "flowers102")), str(first))
    C.fact("Text: higher mean than ResNet-18, SE-ResNet-18, ConvNeXtV2-Nano, RepViT-M1.5 on every benchmark",
           all(mn[(b, "twistnet18")] > mn[(b, m)] for b in BENCHMARKS
               for m in ("resnet18", "seresnet18", "convnextv2_nano", "repvit_m1_5")), "")
    C.fact("Text: ConvNeXt-Tiny and Swin-Tiny below TwistNet-18 on every benchmark",
           all(mn[(b, "twistnet18")] > mn[(b, m)] for b in BENCHMARKS for m in ("convnext_tiny", "swin_tiny")), "")
    C.num("Text: Group-2 parameters ~2.4x", "2.4",
          st.mean([T["params"]["convnext_tiny"], T["params"]["swin_tiny"]]) / T["params"]["twistnet18"])
    C.num("Text/abstract: parameter overhead 3.5%", "3.5", 100 * (T["params"]["twistnet18"] / T["params"]["resnet18"] - 1))
    sel = T["selected"]
    fam = lambda m: [sel[(b, m)].split("_")[0] for b in BENCHMARKS]
    C.fact("Text: ResNet-18 and RepViT-M1.5 select SGD at the largest learning rate on three of four benchmarks",
           all(sum(sel[(b, m)] == "sgd_lr0.1" for b in BENCHMARKS) == 3 for m in ("resnet18", "repvit_m1_5")), "")
    C.fact("Text: ConvNeXtV2-Nano, ConvNeXt-Tiny and Swin-Tiny select AdamW on at least three",
           all(fam(m).count("adamw") >= 3 for m in ("convnextv2_nano", "convnext_tiny", "swin_tiny")), "")
    C.fact("Text: SE-ResNet-18, FastViT-SA12 and TwistNet-18 select from both families",
           all(len(set(fam(m))) == 2 for m in ("seresnet18", "fastvit_sa12", "twistnet18")), "")
    C.fact("Text: no recipe is selected for every model",
           not any(all(sel[(b, m)] == t for b in BENCHMARKS for m in MODELS) for t in RECIPES), "")
    br = {b: cm[(b, "twistnet18")] - cm[(b, "twistnet18_nobranch")] for b in BENCHMARKS}
    C.fact("Text: with AIS the branch raises mean accuracy over the backbone on all four benchmarks",
           all(v > 0 for v in br.values()), str({k: round(v, 2) for k, v in br.items()}))
    na = {b: cm[(b, "twistnet18_noais")] - cm[(b, "twistnet18_nobranch")] for b in BENCHMARKS}
    C.fact("Text: without AIS the branch falls below the backbone on DTD and moves the others by < 0.5",
           na["dtd"] < 0 and all(abs(na[b]) < 0.5 for b in BENCHMARKS if b != "dtd"),
           str({k: round(v, 2) for k, v in na.items()}))
    ra = {b: cm[(b, "twistnet18")] - cm[(b, "twistnet18_noais")] for b in BENCHMARKS}
    C.fact("Text: removing AIS lowers accuracy on every benchmark, most on DTD",
           all(v > 0 for v in ra.values()) and max(ra, key=ra.get) == "dtd", str({k: round(v, 2) for k, v in ra.items()}))
    C.num("Text: removing AIS costs 1.9 points on DTD", "1.9", ra["dtd"])
    ad = [abs(cm[(b, "twistnet18_additive")] - cm[(b, "twistnet18")]) for b in BENCHMARKS]
    C.fact("Text: additive and product pairing differ by at most 0.3 points on each benchmark",
           max(ad) <= 0.3 + 0.05, str([round(x, 2) for x in ad]))
    C.fact("Text/abstract: additive pairing reaches the same mean accuracy (printed avg equal)",
           f"{T['comp_avg']['twistnet18_additive']:.2f}" == f"{T['comp_avg']['twistnet18']:.2f}",
           f"{T['comp_avg']['twistnet18_additive']:.4f} vs {T['comp_avg']['twistnet18']:.4f}")
    C.num("Text: learned mixing has 10K more parameters", "10",
          (T["params"]["twistnet18_mix1x1"] - T["params"]["twistnet18"]) / 1e3)
    C.fact("Text: learned mixing is lower on DTD",
           cm[("dtd", "twistnet18_mix1x1")] < cm[("dtd", "twistnet18")], "")
    C.num("Text: on DTD displacement adds about one point over same position", "1",
          T["between"][("dtd", "twistnet18", "twistnet18_identity")]["mean"])
    C.fact("Text: frozen shift adds the same amount as the learned kernel on DTD",
           abs(T["between"][("dtd", "twistnet18_frozenshift", "twistnet18_identity")]["mean"]
               - T["between"][("dtd", "twistnet18", "twistnet18_identity")]["mean"]) < 0.1,
           f"{T['between'][('dtd', 'twistnet18_frozenshift', 'twistnet18_identity')]['mean']:.2f} vs "
           f"{T['between'][('dtd', 'twistnet18', 'twistnet18_identity')]['mean']:.2f}")
    sp = {b: cm[(b, "twistnet18_identity")] - cm[(b, "twistnet18")] for b in ("fmd", "cub200", "flowers102")}
    C.fact("Text: on FMD, CUB-200, Flowers-102 same position reaches the accuracy of the displaced field",
           all(v >= -0.05 for v in sp.values()), str({k: round(v, 2) for k, v in sp.items()}))
    di = {b: cm[(b, "twistnet18_directional")] - cm[(b, "twistnet18")] for b in ("dtd", "fmd", "cub200")}
    C.fact("Text: directional variant keeps the other benchmarks within 0.4 points",
           all(abs(v) <= 0.4 for v in di.values()), str({k: round(v, 2) for k, v in di.items()}))
    C.fact("Text: directional variant is the strongest configuration of the component table",
           max(T["comp_avg"], key=T["comp_avg"].get) == "twistnet18_directional", "")
    C.num("Text: directional variant mean over the four benchmarks 56.4", "56.4", T["comp_avg"]["twistnet18_directional"])

    n_bad = sum(not ok for *_, ok in C.items)
    L = ["# Number check", "",
         f"Paper source: `{paper_dir}`", "",
         f"{len(C.items)} items, {len(C.items) - n_bad} MATCH, {n_bad} MISMATCH.", "",
         "A number matches when the regenerated value rounds to the printed value at the printed precision.", "",
         "## Mismatches", ""]
    L += [f"- {w}: paper {p}, regenerated {v}" for w, p, v, ok in C.items if not ok] or ["None."]
    L += ["", "## All items", "", "| Item | Paper | Regenerated | Result |", "|---|---|---|---|"]
    L += [f"| {w} | {p} | {v} | {'MATCH' if ok else 'MISMATCH'} |" for w, p, v, ok in C.items]
    check_out.parent.mkdir(parents=True, exist_ok=True)
    check_out.write_text("\n".join(L) + "\n", encoding="utf8")
    print(f"number check: {len(C.items)} items, {len(C.items) - n_bad} MATCH, {n_bad} MISMATCH -> {check_out}")
    for w, p, v, ok in C.items:
        if not ok:
            print(f"  MISMATCH {w}: paper {p}, regenerated {v}")
    return n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", action="append", required=True,
                    help="run directory or runs.csv; repeat to combine several sources")
    ap.add_argument("--out", required=True, help="directory for tables.md and the difference CSVs")
    ap.add_argument("--csv-out", default=None,
                    help="where to write runs.csv when --runs gives run folders (default <out>/runs.csv)")
    ap.add_argument("--selected-out", default=None, help="write the selected recipes (YAML) here")
    ap.add_argument("--markdown", action="store_true", help="print the Markdown tables")
    ap.add_argument("--check-against", default=None, help="directory with paper.tex and Supplementary_Material.tex")
    ap.add_argument("--check-out", default=None)
    a = ap.parse_args()

    rows = load_runs(a.runs)
    counts = {}
    for r in rows:
        counts[r["phase"]] = counts.get(r["phase"], 0) + 1
    print("runs per phase:", dict(sorted(counts.items())))
    if any(not Path(s).is_file() for s in a.runs):
        write_runs_csv(rows, Path(a.csv_out) if a.csv_out else Path(a.out) / "runs.csv")
    if a.selected_out:
        write_selected(select(rows)[1], Path(a.selected_out))
        if not counts.get("main"):
            print(f"selected recipes written to {a.selected_out}; no main runs, no tables")
            return
    T = compute(rows)
    md = write_outputs(T, Path(a.out))
    if a.markdown:
        print(md)
    if a.check_against:
        out = Path(a.check_out) if a.check_out else Path(a.out) / "NUMBER_CHECK.md"
        sys.exit(1 if check(T, Path(a.check_against), out) else 0)


if __name__ == "__main__":
    main()
