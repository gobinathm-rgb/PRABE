# %% [markdown]
# # TIHM real-world validation -- evaluation
#
# * Per-resident calibrated day score = day score / resident's threshold, where the threshold
#   is the highest calibration-day score (split-conformal level 1 - 1/(n+1) = 0.875 for n = 7).
# * Threshold-free: pooled day-level PR-AUC / ROC-AUC on calibrated scores across residents,
#   and mean within-resident ROC-AUC (residents with >= 1 positive test day).
# * Operating point: day flagged if calibrated score > 1. Recall of target days, alert rate
#   on unlabelled days ("false alerts" -- an upper bound, labels are incomplete).
#   Sensitivity analysis: a target day also counts as detected if the day before or after
#   is flagged (+-1 day tolerance).
# * Uncertainty: resident-level cluster bootstrap (2,000 resamples), paired across methods.

# %%
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
SC = HERE / "outputs_tihm" / "scores"
TAB = HERE / "outputs_tihm" / "tables"
FIG = HERE.parent / "outputs_v2" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
METHODS = ["PRABE", "Daily-count z", "IsolationForest", "OC-SVM", "PCA", "AE-MLP", "LSTM-AD"]
N_BOOT, RNG = 2000, np.random.default_rng(11)


def load(method):
    out = {}
    for f in sorted(SC.glob(f"{method}__*.npz")):
        if f.name.split("__")[0] != method:
            continue
        d = np.load(f, allow_pickle=True)
        thr = float(d["cal"].max())
        out[str(d["pid"])] = dict(raw=d["test"], cal_score=d["test"] / thr, thr=thr,
                                  agitation=d["agitation"], any_label=d["any_label"],
                                  extra=json.loads(str(d["extra"])))
    return out


R = {m: load(m) for m in METHODS + ["PRABE+sleep"]}
PIDS = sorted(R["PRABE"])
assert all(set(R[m]) == set(PIDS) for m in METHODS), {m: len(R[m]) for m in METHODS}
SLEEP_PIDS = sorted(R["PRABE+sleep"])


def pooled(res, pids, target, key="cal_score"):
    y = np.concatenate([res[p][target] for p in pids])
    s = np.concatenate([res[p][key] for p in pids])
    if y.min() == y.max():
        return np.nan, np.nan
    return average_precision_score(y, s), roc_auc_score(y, s)


def within_roc(res, pids, target):
    v = [roc_auc_score(res[p][target], res[p]["raw"]) for p in pids
         if 0 < res[p][target].sum() < len(res[p][target])]
    return np.mean(v) if v else np.nan


def operating(res, pids, target):
    rec, rec_tol, n_pos, fa, n_neg, alerts, days = 0, 0, 0, 0, 0, 0, 0
    for p in pids:
        y, f = res[p][target], res[p]["cal_score"] > 1
        ftol = f | np.r_[f[1:], False] | np.r_[False, f[:-1]]
        rec += (f & (y == 1)).sum(); rec_tol += (ftol & (y == 1)).sum(); n_pos += y.sum()
        clean = res[p]["any_label"] == 0
        fa += (f & clean).sum(); n_neg += clean.sum(); alerts += f.sum(); days += len(y)
    return dict(recall=rec / n_pos, recall_pm1=rec_tol / n_pos,
                alert_rate_unlabelled=fa / n_neg, alerts_per_30d=30 * alerts / days)


def boot(methods, pids, target, key="cal_score", ref="PRABE"):
    stats = {m: [] for m in methods}
    pids = np.array(pids)
    for _ in range(N_BOOT):
        draw = RNG.choice(pids, len(pids), replace=True)
        for m in methods:
            y = np.concatenate([R[m][p][target] for p in draw])
            s = np.concatenate([R[m][p][key] for p in draw])
            stats[m].append(average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan)
    stats = {m: np.array(v) for m, v in stats.items()}
    rows = {}
    for m in methods:
        d = stats[m]
        row = dict(ci_lo=np.nanpercentile(d, 2.5), ci_hi=np.nanpercentile(d, 97.5))
        if m != ref:
            diff = stats[ref] - d
            ok = ~np.isnan(diff)
            row.update(diff=np.nanmean(diff), p=min(1.0, 2 * min((diff[ok] <= 0).mean(), (diff[ok] >= 0).mean())))
        rows[m] = row
    return pd.DataFrame(rows).T


# %% main table ----------------------------------------------------------------
tables = {}
for target in ("agitation", "any_label"):
    rows = []
    b = boot(METHODS, PIDS, target)
    for m in METHODS:
        pr, roc = pooled(R[m], PIDS, target)
        rows.append(dict(method=m, pr_auc=pr, pr_ci_lo=b.ci_lo[m], pr_ci_hi=b.ci_hi[m],
                         p_vs_prabe=b.p.get(m, np.nan) if "p" in b else np.nan,
                         roc_auc=roc, within_roc=within_roc(R[m], PIDS, target),
                         **operating(R[m], PIDS, target)))
    t = pd.DataFrame(rows).set_index("method")
    base = np.concatenate([R["PRABE"][p][target] for p in PIDS]).mean()
    t.attrs["base_rate"] = base
    tables[target] = t
    t.to_csv(TAB / f"tihm_main_{target}.csv")
    print(f"\n=== target: {target} (base rate {base:.3f}) ===")
    print(t.round(3).to_string())

# %% personalised vs raw (population) scores -----------------------------------
rows = []
for m in ("PRABE", "OC-SVM", "LSTM-AD"):
    for target in ("agitation", "any_label"):
        pc, rc = pooled(R[m], PIDS, target, "cal_score")
        pr_, rr = pooled(R[m], PIDS, target, "raw")
        rows.append(dict(method=m, target=target, pr_calibrated=pc, pr_raw=pr_, roc_calibrated=rc, roc_raw=rr))
cal_vs_raw = pd.DataFrame(rows)
cal_vs_raw.to_csv(TAB / "tihm_calibrated_vs_raw.csv", index=False)
print("\n", cal_vs_raw.round(3).to_string())
# bootstrap difference calibrated - raw for PRABE (agitation and any label)
for target in ("agitation", "any_label"):
    d = []
    for _ in range(N_BOOT):
        draw = RNG.choice(PIDS, len(PIDS), replace=True)
        y = np.concatenate([R["PRABE"][p][target] for p in draw])
        if not 0 < y.sum() < len(y):
            continue
        a = average_precision_score(y, np.concatenate([R["PRABE"][p]["cal_score"] for p in draw]))
        c = average_precision_score(y, np.concatenate([R["PRABE"][p]["raw"] for p in draw]))
        d.append(a - c)
    d = np.array(d)
    print(f"PRABE calibrated - raw PR-AUC ({target}): {d.mean():.3f} "
          f"[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}] "
          f"p={min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())):.3f}")

# %% sleep-sensor ablation (residents with a sleep mat) ---------------------------
rows = []
for m in ("PRABE", "PRABE+sleep"):
    for target in ("agitation", "any_label"):
        pr, roc = pooled(R[m], SLEEP_PIDS, target)
        n_pos = int(np.concatenate([R[m][p][target] for p in SLEEP_PIDS]).sum())
        rows.append(dict(method=m, target=target, residents=len(SLEEP_PIDS), positive_days=n_pos,
                         pr_auc=pr, roc_auc=roc, **operating(R[m], SLEEP_PIDS, target)))
sleep = pd.DataFrame(rows)
sleep.to_csv(TAB / "tihm_sleep_ablation.csv", index=False)
print("\n", sleep.round(3).to_string())

# %% training log ----------------------------------------------------------------
ep = [R["PRABE"][p]["extra"] for p in PIDS]
print("\nPRABE epochs run: mean %.1f, at cap %d/%d; seconds mean %.0f" % (
    np.mean([e["epochs_run"] for e in ep]), sum(e["epochs_run"] >= 200 for e in ep), len(ep),
    np.mean([e["seconds"] for e in ep])))

# %% figure ------------------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#666666", "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
BLUE, GRAY, TEXT = "#257de0", "#b3b3b3", "#191919"
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (target, label) in zip(axes, [("agitation", "(a) Agitation days"),
                                      ("any_label", "(b) Any labelled day")]):
    t = tables[target]
    y = np.arange(len(METHODS))[::-1]
    for yi, m in zip(y, METHODS):
        ax.barh(yi, t.pr_auc[m], color=BLUE if m == "PRABE" else GRAY, height=0.6)
        ax.errorbar(t.pr_auc[m], yi, xerr=[[t.pr_auc[m] - t.pr_ci_lo[m]], [t.pr_ci_hi[m] - t.pr_auc[m]]],
                    color=TEXT, capsize=2.5, lw=0.9)
        ax.text(t.pr_ci_hi[m] + 0.006, yi, f"{t.pr_auc[m]:.3f}", va="center", fontsize=7.5, color=TEXT)
    ax.axvline(t.attrs["base_rate"], color=TEXT, ls="--", lw=0.9)
    ax.text(t.attrs["base_rate"], -0.85, " chance level", fontsize=7.5, color=TEXT, va="center")
    ax.set_ylim(-1.2, len(METHODS) - 0.4)
    ax.set_yticks(y, [m.replace("IsolationForest", "Isolation Forest") for m in METHODS])
    ax.set_xlim(0, t.pr_ci_hi.max() * 1.25)
    ax.set_xlabel("Pooled day-level PR-AUC (95% CI)")
    ax.set_title(label, fontsize=9, loc="left")
    ax.grid(axis="y", visible=False)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"FigH_tihm_pr_auc.{ext}")
print("figure saved")

# %% alarm burden: per-resident vs population threshold (central claim of the paper) -----
def burden(m):
    rows = []
    allcal = np.concatenate([np.load(SC / f"{m}__{p}.npz")["cal"] for p in PIDS])
    n = len(allcal)
    pop_thr = np.quantile(allcal, min(1, np.ceil((n + 1) * (1 - 1 / 8)) / n), method="higher")
    for rule in ("per-resident", "population"):
        rates, rec_n, pos_n = [], 0, 0
        for p in PIDS:
            r = R[m][p]
            f = r["cal_score"] > 1 if rule == "per-resident" else r["raw"] > pop_thr
            clean = r["any_label"] == 0
            rates.append(f[clean].mean())
            rec_n += (f & (r["agitation"] == 1)).sum(); pos_n += r["agitation"].sum()
        rates = np.array(rates)
        rows.append(dict(method=m, threshold=rule, mean_alert_rate=rates.mean(), sd=rates.std(),
                         min=rates.min(), max=rates.max(), residents_over_30pct=int((rates > 0.30).sum()),
                         residents_zero=int((rates == 0).sum()), agitation_recall=rec_n / pos_n))
    return rows

bur = pd.DataFrame(sum([burden(m) for m in ("PRABE", "IsolationForest", "OC-SVM")], []))
bur.to_csv(TAB / "tihm_alarm_burden.csv", index=False)
print("\n", bur.round(3).to_string())

# within-resident ROC-AUC with resident bootstrap CI
pos_p = [p for p in PIDS if 0 < R["PRABE"][p]["agitation"].sum()]
wr = {m: np.array([roc_auc_score(R[m][p]["agitation"], R[m][p]["raw"]) for p in pos_p]) for m in METHODS}
rows = []
for m in METHODS:
    bs = [];  diff = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, len(pos_p), len(pos_p))
        bs.append(wr[m][i].mean()); diff.append(wr["PRABE"][i].mean() - wr[m][i].mean())
    diff = np.array(diff)
    rows.append(dict(method=m, within_roc=wr[m].mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                     p_vs_prabe=np.nan if m == "PRABE" else min(1, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))))
wroc = pd.DataFrame(rows).set_index("method")
wroc.to_csv(TAB / "tihm_within_roc.csv")
print(f"\nwithin-resident ROC-AUC, agitation ({len(pos_p)} residents)\n", wroc.round(3).to_string())
