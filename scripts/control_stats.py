"""Statistics of the controls (tuned unit-BN ResNet-18, initialization variants), Holm adjustment,
equivalence tests, and the comparisons on test images not used by the recipe selection.

    python scripts/control_stats.py results/runs.csv results/runs_controls.csv scripts/paired_stats.py results/control_stats.json
"""
import importlib.util, json, sys
import numpy as np, pandas as pd
from scipy import stats as st
spec = importlib.util.spec_from_file_location("ps", sys.argv[3]); ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
B = ps.B
base = ps.load(sys.argv[1])
new = pd.read_csv(sys.argv[2]); tune = new[new.phase == "unitbn_tune"].copy(); new = new[new.phase != "unitbn_tune"].copy()
new["acc"] = new.test_acc * 100
TUNED = "resnet18_unitbn"
new.loc[new.phase == "unitbn_main", "model"] = TUNED
sel = {"dtd": "adamw_lr1e-3", "fmd": "sgd_lr0.1", "cub200": "sgd_lr0.1", "flowers102": "sgd_lr0.1"}
reuse = base[(base.model == "twistnet18_nobranch") & (base.benchmark != "fmd")].copy(); reuse["model"] = TUNED
runs = pd.concat([base, new, reuse], ignore_index=True)

def holm(ps_):
    o = sorted(range(len(ps_)), key=lambda i: ps_[i]); m = len(ps_); adj = [0] * m; run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps_[i])); adj[i] = run
    return adj

def family(pairs, benches=None, with_avg=True):
    """pairs: list of (a,b[,bench list]); Holm over all per-benchmark tests, separately over averages."""
    res = {}
    for item in pairs:
        a, b = item[:2]; bl = item[2] if len(item) > 2 else B
        rows = {bn: ps.analyse(runs, a, b, bn) for bn in bl}
        res[f"{a}|{b}"] = {"rows": rows, "avg": ps.average([rows[x] for x in B]) if (with_avg and len(bl) == 4) else None}
    allp = [(k, bn) for k, v in res.items() for bn in v["rows"]]
    adj = holm([res[k]["rows"][bn]["p"] for k, bn in allp])
    for (k, bn), a in zip(allp, adj): res[k]["rows"][bn]["p_holm"] = a
    ak = [k for k, v in res.items() if v["avg"] is not None]
    if ak:
        aa = holm([res[k]["avg"]["p"] for k in ak])
        for k, a in zip(ak, aa): res[k]["avg"]["p_holm"] = a
    return res

out = {}
out["table3b"] = family([("twistnet18", m) for m in ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5", TUNED]])
V = ["twistnet18_additive", "twistnet18_mix1x1", "twistnet18_identity", "twistnet18_frozenshift", "twistnet18_directional", "twistnet18_noais", "twistnet18_nobranch"]
out["table4"] = family([(v, "twistnet18") for v in V] + [("twistnet18_dirkernel", "twistnet18", ["flowers102"]), ("twistnet18_smallproj", "twistnet18", ["flowers102"])])
out["tableS4"] = family([("twistnet18", "convnext_tiny"), ("twistnet18", "swin_tiny"), (TUNED, "resnet18"),
                         ("twistnet18_noais", "twistnet18_nobranch"),
                         ("twistnet18_directional", "twistnet18_smallproj", ["flowers102"])])
# TOST 90% intervals of averages
def ci90(r):
    t = st.t.ppf(0.95, r["df"]) if np.isfinite(r["df"]) else st.norm.ppf(0.95)
    return [r["mean"] - t * r["se"], r["mean"] + t * r["se"]]
tost = {}
for fam, k in [("table4", f"{v}|twistnet18") for v in V] + [("table3b", "twistnet18|fastvit_sa12"), ("table3b", f"twistnet18|{TUNED}")]:
    r = out[fam][k]["avg"]; tost[k] = {"ci90": ci90(r), "equiv_1pt": bool(-1 < ci90(r)[0] and ci90(r)[1] < 1)}
out["tost"] = tost
# accuracy summaries
acc = runs.groupby(["model", "benchmark"]).acc.agg(["mean", "std", "count"])
out["acc"] = {f"{m}|{b}": {"mean": float(r["mean"]), "std": float(r["std"]), "n": int(r["count"])} for (m, b), r in acc.iterrows()}
M8 = ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5", "twistnet18", "convnext_tiny", "swin_tiny"]
mm = runs[runs.model.isin(M8 + [TUNED])].groupby(["model", "benchmark"]).acc.mean().unstack()
out["rank9"] = mm.rank(ascending=False).mean(axis=1).to_dict()
out["avg9"] = mm.mean(axis=1).to_dict()
# FMD without the partition whose test set is the tuning validation set (fold 2, seed 42)
fm = runs[~((runs.benchmark == "fmd") & (runs.fold == 2) & (runs.seed == 42))]
save = ps.analyse
excl = {}
for m in ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5", "convnext_tiny", "swin_tiny", TUNED]:
    excl[m] = ps.analyse(fm, "twistnet18", m, "fmd")
mf = fm[(fm.benchmark == "fmd") & fm.model.isin(M8)].groupby("model").acc.mean()
_ad = holm([excl[m]["p"] for m in excl])
for m, a_ in zip(excl, _ad): excl[m]["p_holm"] = a_
out["fmd_excl"] = {"diffs": excl, "acc": mf.to_dict(), "rank": mf.rank(ascending=False).to_dict()}
# DTD split 1 only (its test set is disjoint from the tuning validation set)
d1 = runs[(runs.benchmark == "dtd") & (runs.fold == 1) & runs.model.isin(M8)].groupby("model").acc.mean()
out["dtd_split1"] = {"acc": d1.to_dict(), "rank": d1.rank(ascending=False).to_dict()}
# tuning table rows for the tuned model
out["tune_unitbn"] = {f"{r.benchmark}|{r.recipe}": float(r.best_val_acc) * 100 for r in tune.itertuples()}
json.dump(out, open(sys.argv[4], "w"), indent=1, default=float)
def show(fam):
    print("==", fam)
    for k, v in out[fam].items():
        s = " ".join(f"{bn}:{r['mean']:+.2f}±{r['hw']:.2f}(p{r['p']:.3f},h{r['p_holm']:.3f})" for bn, r in v["rows"].items())
        a = v["avg"]; s += f" | avg {a['mean']:+.2f}±{a['hw']:.2f}(p{a['p']:.4f},h{a['p_holm']:.4f})" if a else ""
        print(" ", k, s)
for f in ["table3b", "table4", "tableS4"]: show(f)
print("tost", json.dumps(tost, indent=0, default=float))
print("rank9", out["rank9"]); print("fmd_excl rank", out["fmd_excl"]["rank"]); print({k: round(v['mean'],2) for k,v in excl.items()})
print({k: round(v['p'],4) for k,v in excl.items()})
print("dtd split1", out["dtd_split1"])
