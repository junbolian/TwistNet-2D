"""
Paired differences with dependence-aware 95% confidence intervals for TwistNet-2D.

Input: results/runs.csv of the public repository (one row per run; phases main and components).

Two models are compared through d = accuracy(A) - accuracy(B) within each run (same partition
and seed). The variance of the mean difference follows the design of each benchmark.

DTD  (ten official splits x seeds 42, 43, 44; each seed is used on every split)
    V = (1/J + n_te/n_tr) * S2_split + S2_seed / 3
    S2_split : variance of the ten split-level differences (seeds averaged within a split);
               corrected resampled t-test of Nadeau and Bengio (2003), J = 10,
               n_te/n_tr = 1880/3760 (test images over training and validation images)
    S2_seed  : variance of the three seed-level differences (splits averaged within a seed)
FMD  (five-fold rotation, redrawn for each of three seeds: 15 partitions)
    V = (1/J + n_te/n_tr) * S2, J = 15, n_te/n_tr = 200/800
    corrected repeated k-fold cross-validation t-test (Bouckaert and Frank, 2004)
CUB-200  (one official test partition; three seeds x five validation holdouts)
    V = S2_seed / 3 + [pA(1-pA) + pB(1-pB)] / n_te, n_te = 5794
Flowers-102  (one official partition; 15 seeds)
    V = S2 / 15 + [pA(1-pA) + pB(1-pB)] / n_te, n_te = 6149

Intervals are two-sided 95% t intervals. Degrees of freedom: J - 1 on FMD, Satterthwaite's
approximation elsewhere (the binomial term has infinite degrees of freedom). The interval of
the unweighted mean over the four benchmarks combines the four variances (divided by 16), with
Satterthwaite degrees of freedom. p-values are two-sided and not adjusted for multiplicity.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

B = ["dtd", "fmd", "cub200", "flowers102"]
NTEST = {"dtd": 1880, "fmd": 200, "cub200": 5794, "flowers102": 6149}
RATIO = {"dtd": 1880 / 3760, "fmd": 200 / 800}


def load(path):
    runs = pd.read_csv(path)
    runs = runs[runs.phase.isin(["main", "components"])].copy()
    runs["acc"] = runs["test_acc"] * 100
    return runs


def paired(runs, a, b, bench):
    A = runs[(runs.model == a) & (runs.benchmark == bench)].set_index(["fold", "seed"])["acc"]
    Bm = runs[(runs.model == b) & (runs.benchmark == bench)].set_index(["fold", "seed"])["acc"]
    assert set(A.index) == set(Bm.index) and len(A) == len(Bm), (a, b, bench)
    Bm = Bm.reindex(A.index)
    return A - Bm, A, Bm


def satterthwaite(parts):
    """parts: list of (variance contribution, degrees of freedom); returns (V, df)."""
    V = sum(v for v, _ in parts)
    den = sum(v * v / df for v, df in parts if np.isfinite(df) and v > 0)
    return V, (V * V / den if den > 0 else np.inf)


def analyse(runs, a, b, bench):
    d, A, Bm = paired(runs, a, b, bench)
    mean = float(d.mean())
    out = dict(a=a, b=b, bench=bench, mean=mean, n_runs=int(len(d)), sd_run=float(d.std(ddof=1)),
               higher=int((d > 1e-9).sum()), lower=int((d < -1e-9).sum()), equal=int((d.abs() <= 1e-9).sum()))
    if bench == "dtd":
        s2_split = d.groupby(level="fold").mean().var(ddof=1)
        s2_seed = d.groupby(level="seed").mean().var(ddof=1)
        parts = [((1 / 10 + RATIO["dtd"]) * s2_split, 9), (s2_seed / 3, 2)]
        out.update(s2_split=float(s2_split), s2_seed=float(s2_seed))
    elif bench == "fmd":
        parts = [((1 / len(d) + RATIO["fmd"]) * d.var(ddof=1), len(d) - 1)]
    else:
        pA, pB = A.mean() / 100, Bm.mean() / 100
        v_test = (pA * (1 - pA) + pB * (1 - pB)) / NTEST[bench] * 1e4      # squared points
        if bench == "cub200":
            s2_seed = d.groupby(level="seed").mean().var(ddof=1)
            parts = [(s2_seed / 3, 2), (v_test, np.inf)]
            out.update(s2_seed=float(s2_seed))
        else:
            parts = [(d.var(ddof=1) / len(d), len(d) - 1), (v_test, np.inf)]
        out.update(se_test=float(np.sqrt(v_test)))
    V, df = satterthwaite(parts)
    se = float(np.sqrt(V))
    tq = st.t.ppf(0.975, df) if np.isfinite(df) else st.norm.ppf(0.975)
    p = 2 * (st.t.sf(abs(mean) / se, df) if np.isfinite(df) else st.norm.sf(abs(mean) / se))
    out.update(se=se, df=float(df), hw=float(tq * se), lo=mean - tq * se, hi=mean + tq * se, p=float(p))
    return out


def average(rows):
    m = float(np.mean([r["mean"] for r in rows]))
    V, df = satterthwaite([(r["se"] ** 2 / 16, r["df"]) for r in rows])
    se = float(np.sqrt(V))
    tq = st.t.ppf(0.975, df) if np.isfinite(df) else st.norm.ppf(0.975)
    p = 2 * (st.t.sf(abs(m) / se, df) if np.isfinite(df) else st.norm.sf(abs(m) / se))
    return dict(mean=m, se=se, df=float(df), hw=float(tq * se), lo=m - tq * se, hi=m + tq * se, p=float(p))


BASELINES = ["resnet18", "seresnet18", "convnextv2_nano", "fastvit_sa12", "repvit_m1_5", "convnext_tiny", "swin_tiny"]
VARIANTS = ["twistnet18_additive", "twistnet18_mix1x1", "twistnet18_identity", "twistnet18_frozenshift",
            "twistnet18_directional", "twistnet18_noais", "twistnet18_nobranch"]
EXTRA = [("twistnet18", "twistnet18_nobranch"), ("twistnet18_directional", "twistnet18_nobranch"),
         ("twistnet18_noais", "twistnet18_nobranch"), ("twistnet18_nobranch", "resnet18"),
         ("twistnet18_directional", "twistnet18_frozenshift"), ("twistnet18_frozenshift", "twistnet18_identity")]


def run_all(path):
    runs = load(path)
    comps = [("twistnet18", x) for x in BASELINES] + [(x, "twistnet18") for x in VARIANTS] + EXTRA
    res = {}
    for a, b in comps:
        rows = [analyse(runs, a, b, bench) for bench in B]
        res[f"{a}|{b}"] = dict(rows={r["bench"]: r for r in rows}, avg=average(rows))
    return res


if __name__ == "__main__":
    res = run_all(sys.argv[1])
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    for key, v in res.items():
        print("\n" + key.replace("|", "  minus  "))
        for bench in B:
            r = v["rows"][bench]
            print(f"  {bench:11s} {r['mean']:+6.2f} +- {r['hw']:5.2f}  p={r['p']:.4f}  se {r['se']:.3f} df {r['df']:6.1f}  "
                  f"H/L/E {r['higher']}/{r['lower']}/{r['equal']}")
        a = v["avg"]
        print(f"  {'average':11s} {a['mean']:+6.2f} +- {a['hw']:5.2f}  p={a['p']:.4f}  se {a['se']:.3f} df {a['df']:6.1f}")
