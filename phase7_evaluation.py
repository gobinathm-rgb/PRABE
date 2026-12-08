# %% [markdown]
# # Phase 7 (v2): Evaluation, statistics, tables and figures
#
# Every number in every table and figure is computed here from the score files
# saved by Phases 5-6. **Nothing is typed in by hand, and no label is synthesised.**
#
# * Sequence-level: ROC-AUC, PR-AUC (PR-AUC is the headline: anomalies are rare).
# * Operating point (threshold calibrated on calibration days only):
#   precision, recall, F1, specificity, **event recall**, **false alarms per day**,
#   median detection delay.
# * Uncertainty: paired day-block bootstrap (1,000 resamples of test days per user);
#   95% CI and two-sided p-value for each method's difference from PRABE.

# %%
import json
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from prabe_common import (SCORE_PATH, TABLE_PATH, FIG_PATH, DATA_PATH, USERS, SPLITS,
                          PRABE_CFG, load_user, thr_3sigma, thr_conformal, thr_time_of_day,
                          event_metrics, seq_metrics)

N_BOOT = int(__import__("os").environ.get("PRABE_NBOOT", 1000))
N_TEST_DAYS = SPLITS["test"][1] - SPLITS["test"][0] + 1
MAIN = ["PRABE", "IsolationForest", "OC-SVM", "PCA", "AE-MLP", "LSTM-AD"]
PERSONAL = ["PRABE", "Pooled + fine-tune", "Pooled-AE (user threshold)",
            "Pooled-AE (population threshold)"]

# %% [markdown]
# ## 1. Load runs and compute per-run metrics

# %%
EVENTS = {u: load_user(u)["events"] for u in USERS}
EVENT_TYPES = {u: load_user(u)["event_types"] for u in USERS}


def load_runs():
    runs = []
    for f in sorted(glob.glob(str(SCORE_PATH / "*.npz"))):
        r = dict(np.load(f, allow_pickle=True))
        r = {k: (v.item() if v.ndim == 0 else v) for k, v in r.items()}
        r["extra"] = json.loads(r["extra"])
        runs.append(r)
    return runs


def thresholds(r, rule):
    if rule == "3sigma":
        return np.full(len(r["test_scores"]), thr_3sigma(r["cal_scores"]))
    if rule == "conformal":
        return np.full(len(r["test_scores"]), thr_conformal(r["cal_scores"]))
    if rule == "time-of-day":
        return thr_time_of_day(r["cal_scores"], r["cal_end_min"], r["test_end_min"])
    raise ValueError(rule)


def run_metrics(r, rule="conformal"):
    y, s = r["test_y"], r["test_scores"]
    flag = s > thresholds(r, rule)
    out = dict(method=r["method"], user=r["user"], seed=r["seed"], rule=rule,
               roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s))
    out.update(seq_metrics(y, flag.astype(int)))
    out.update(event_metrics(flag, r["test_end"], EVENTS[r["user"]], r["test_day"],
                             r["seq_len"], N_TEST_DAYS))
    return out


runs = load_runs()
print(f"{len(runs)} runs loaded:", sorted({r['method'] for r in runs}))
_present = {r["method"] for r in runs}
MAIN = [m for m in MAIN if m in _present]
PERSONAL = [m for m in PERSONAL if m in _present]
rows = [run_metrics(r, rule) for r in runs for rule in ("conformal", "3sigma", "time-of-day")]
M = pd.DataFrame(rows)
M.to_csv(TABLE_PATH / "all_run_metrics.csv", index=False)

# %% [markdown]
# ## 2. Paired day-block bootstrap for ROC-AUC / PR-AUC

# %%
def bootstrap(methods, seeds=None, metric="pr_auc", ref="PRABE", n_boot=N_BOOT, seed=7):
    rng = np.random.default_rng(seed)
    sel = [r for r in runs if r["method"] in methods and (seeds is None or r["seed"] in seeds)]
    fn = average_precision_score if metric == "pr_auc" else roc_auc_score
    days = np.arange(SPLITS["test"][0], SPLITS["test"][1] + 1)
    day_idx = {(r["method"], r["user"], r["seed"]): {d: np.where(r["test_day"] == d)[0] for d in days}
               for r in sel}
    dist = {m: [] for m in methods}
    for _ in range(n_boot):
        draw = {u: rng.choice(days, size=len(days), replace=True) for u in USERS}
        per = {m: {} for m in methods}
        for r in sel:
            di = day_idx[(r["method"], r["user"], r["seed"])]
            idx = np.concatenate([di[d] for d in draw[r["user"]]])
            y = r["test_y"][idx]
            if y.min() == y.max():
                continue
            per[r["method"]].setdefault(r["user"], []).append(fn(y, r["test_scores"][idx]))
        for m in methods:
            dist[m].append(np.mean([np.mean(v) for v in per[m].values()]))
    dist = {m: np.array(v) for m, v in dist.items()}
    out = []
    for m in methods:
        d = dist[m]
        row = dict(method=m, ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5))
        if m != ref and ref in dist:
            diff = dist[ref] - d
            row.update(diff_vs_ref=diff.mean(), diff_ci_lo=np.percentile(diff, 2.5),
                       diff_ci_hi=np.percentile(diff, 97.5),
                       p_value=min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
        out.append(row)
    return pd.DataFrame(out).set_index("method")


def summary_table(methods, rule="conformal", seeds=None):
    d = M[(M.rule == rule) & M.method.isin(methods)]
    if seeds is not None:
        d = d[d.seed.isin(seeds)]
    per_user = d.groupby(["method", "user"]).mean(numeric_only=True)
    mean = per_user.groupby("method").mean()
    sd = per_user.groupby("method").std()
    cols = ["roc_auc", "pr_auc", "precision", "recall", "f1", "specificity",
            "event_recall", "false_alarms_per_day", "median_delay_min"]
    t = mean[cols].copy()
    for c in ["roc_auc", "pr_auc", "event_recall", "false_alarms_per_day"]:
        t[c + "_sd_users"] = sd[c]
    return t.reindex(methods)


def fmt(t, b):
    out = pd.DataFrame(index=t.index)
    out["ROC-AUC"] = t.roc_auc.map("{:.3f}".format)
    out["PR-AUC [95% CI]"] = [f"{t.pr_auc[m]:.3f} [{b.ci_lo[m]:.3f}, {b.ci_hi[m]:.3f}]" for m in t.index]
    out["Precision"] = t.precision.map("{:.3f}".format)
    out["Recall (seq)"] = t.recall.map("{:.3f}".format)
    out["F1"] = t.f1.map("{:.3f}".format)
    out["Specificity"] = t.specificity.map("{:.3f}".format)
    out["Event recall"] = t.event_recall.map("{:.2f}".format)
    out["False alarms/day"] = t.false_alarms_per_day.map("{:.2f}".format)
    out["Median delay (min)"] = t.median_delay_min.map("{:.0f}".format)
    if "p_value" in b:
        out["dPR-AUC PRABE - method [95% CI], p"] = [
            "--" if m == "PRABE" or pd.isna(b.p_value.get(m)) else
            f"{b.diff_vs_ref[m]:+.3f} [{b.diff_ci_lo[m]:+.3f}, {b.diff_ci_hi[m]:+.3f}], p={b.p_value[m]:.3f}"
            for m in t.index]
    return out

# %% [markdown]
# ## 3. Tables

# %%
tables = {}
# Table A: main comparison (all seeds)
tA = summary_table(MAIN)
bA = bootstrap(MAIN)
tables["TableA_main_comparison"] = fmt(tA, bA)

# Table B: personalisation
tB = summary_table(PERSONAL)
bB = bootstrap(PERSONAL)
tables["TableB_personalisation"] = fmt(tB, bB)

# Table C: threshold rules for PRABE
tC = pd.concat({rule: summary_table(["PRABE"], rule).iloc[0]
                for rule in ("3sigma", "conformal", "time-of-day")}, axis=1).T
tables["TableC_threshold_rules"] = tC[["precision", "recall", "f1", "specificity", "event_recall",
                                       "false_alarms_per_day", "median_delay_min"]].round(3)

# Table D: ablations (compared with PRABE on the SAME seeds as the ablation runs)
abl = sorted({r["method"] for r in runs if r["method"].startswith("PRABE ") or r["method"].startswith("PRABE-")})
abl = [a for a in abl if {r["user"] for r in runs if r["method"] == a} == set(USERS)]   # complete variants only
abl_seeds = sorted({r["seed"] for r in runs if r["method"] in abl}) or [0]
if abl:
    tD = summary_table(["PRABE"] + abl, seeds=abl_seeds)
    bD = bootstrap(["PRABE"] + abl, seeds=abl_seeds)
    tables["TableD_ablations"] = fmt(tD, bD)

# Table E: PRABE per user
pu = M[(M.method == "PRABE") & (M.rule == "conformal")].groupby("user").mean(numeric_only=True)
tables["TableE_PRABE_per_user"] = pu[["roc_auc", "pr_auc", "precision", "recall", "specificity",
                                      "event_recall", "false_alarms_per_day"]].round(3)

# Table F: event recall by anomaly type (conformal threshold)
def recall_by_type(method, rule="conformal"):
    hits = {}
    for r in runs:
        if r["method"] != method:
            continue
        flag = r["test_scores"] > thresholds(r, rule)
        start = r["test_end"] - r["seq_len"] + 1
        for (s, e), k in zip(EVENTS[r["user"]], EVENT_TYPES[r["user"]]):
            det = (flag & (r["test_end"] >= s) & (start <= e)).any()
            hits.setdefault(k, []).append(det)
    return {k: np.mean(v) for k, v in hits.items()}

tables["TableF_event_recall_by_type"] = pd.DataFrame(
    {m: recall_by_type(m) for m in MAIN + [p for p in PERSONAL if p != "PRABE"]}).round(2)

for name, t in tables.items():
    t.to_csv(TABLE_PATH / f"{name}.csv")
    print(f"\n=== {name} ===\n{t.to_string()}")

# Training configuration and data tables (for the Methods section)
pd.DataFrame([PRABE_CFG]).to_csv(TABLE_PATH / "TableG_training_config.csv", index=False)
pd.read_csv(DATA_PATH / "data_summary.csv").to_csv(TABLE_PATH / "TableH_data_summary.csv", index=False)
ev = pd.read_csv(DATA_PATH / "events.csv")
ev.groupby("type").agg(events=("type", "size"), median_duration_min=("duration_min", "median")) \
  .to_csv(TABLE_PATH / "TableI_anomaly_events.csv")

# %% [markdown]
# ## 4. Figures (journal style: 300 dpi, PDF + PNG)

# %%
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#666666", "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
BLUE, ORANGE, AQUA, GRAY, TEXT = "#257de0", "#f47230", "#00b894", "#b3b3b3", "#191919"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_PATH / f"{name}.{ext}")
    plt.close(fig)


# Fig A: PR-AUC with bootstrap CI, main + personalisation
def bar_ci(t, b, title, name):
    order = list(t.index)
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(order) + 0.9))
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        col = BLUE if m == "PRABE" else GRAY
        ax.barh(yi, t.pr_auc[m], color=col, height=0.6)
        ax.errorbar(t.pr_auc[m], yi, xerr=[[t.pr_auc[m] - b.ci_lo[m]], [b.ci_hi[m] - t.pr_auc[m]]],
                    color=TEXT, capsize=3, lw=1)
        ax.text(b.ci_hi[m] + 0.01, yi, f"{t.pr_auc[m]:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [o.replace("IsolationForest", "Isolation Forest") for o in order])
    ax.set_xlabel("PR-AUC (mean over users; bars = 95% day-block bootstrap CI)")
    ax.set_xlim(0, min(1.0, b.ci_hi.max() + 0.12))
    ax.grid(axis="y", visible=False)
    save(fig, name)

bar_ci(tA, bA, "Anomaly detection, five users, 14 test days each", "FigA_pr_auc_main")
if len(PERSONAL) > 1:
    bar_ci(tB, bB, "Personalised vs population-trained models", "FigB_pr_auc_personalisation")

# Fig C: operating points -- event recall vs false alarms/day
fig, ax = plt.subplots(figsize=(5.2, 3.6))
pts = tA  # main comparison only (Table 6); pooled variants are in Table 8
for m, r in pts.iterrows():
    col = BLUE if m == "PRABE" else GRAY
    ax.scatter(r.false_alarms_per_day, r.event_recall, s=46, color=col, edgecolor="white",
               linewidth=1.5, zorder=3)
    ax.annotate(m.replace("IsolationForest", "Isolation Forest"), (r.false_alarms_per_day, r.event_recall), xytext=(5, 3),
                textcoords="offset points", fontsize=7, color=TEXT)
ax.set_xlabel("False alarms per day (lower is better)")
ax.set_ylabel("Event recall (higher is better)")
ax.set_ylim(-0.02, 1.05)
ax.set_xlim(left=0)
save(fig, "FigC_operating_points")

# Fig D: ablation PR-AUC
if abl:
    bar_ci(tD, bD, f"PRABE ablations (seed(s) {abl_seeds})", "FigD_ablations")

# Fig E: example test day timeline (PRABE, seed 0) for the user with most events
ex_user = max(USERS, key=lambda u: len(EVENTS[u]))
r = next(r for r in runs if r["method"] == "PRABE" and r["user"] == ex_user and r["seed"] == 0)
ev_days = sorted({int(e[0] // 96) for e in EVENTS[ex_user]})
for d in ev_days[:2]:
    m_ = r["test_day"] == d
    t_h = r["test_end_min"][m_] / 60
    thr = thresholds(r, "conformal")[m_]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    for (s, e), k in zip(EVENTS[ex_user], EVENT_TYPES[ex_user]):
        if s // 96 == d:
            ax.axvspan((s % 96) * 0.25, (e % 96 + 1) * 0.25, color=ORANGE, alpha=0.18, lw=0)
            ax.text((s % 96) * 0.25, 1.0, k.replace("_", " "), transform=ax.get_xaxis_transform(),
                    fontsize=7, color=TEXT, va="bottom")
    ax.plot(t_h, r["test_scores"][m_], color=BLUE, lw=1.5, label="PRABE reconstruction error")
    ax.step(t_h, thr, where="mid", color=TEXT, lw=1, ls="--", label="calibrated threshold (conformal 99%)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Time of day (h), end of 2-h sequence")
    ax.set_ylabel("MSE")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    save(fig, f"FigE_timeline_{ex_user}_day{d}")

# Fig F: event recall by anomaly type (PRABE vs best baseline by PR-AUC)
best_base = tA.drop(index="PRABE").pr_auc.idxmax()
tf = tables["TableF_event_recall_by_type"][["PRABE", best_base]]
fig, ax = plt.subplots(figsize=(6.0, 2.8))
x = np.arange(len(tf))
ax.bar(x - 0.2, tf["PRABE"], width=0.38, color=BLUE, label="PRABE")
ax.bar(x + 0.2, tf[best_base], width=0.38, color=ORANGE, label=best_base.replace("IsolationForest", "Isolation Forest"))
ax.set_xticks(x, [i.replace("_", "\n") for i in tf.index], fontsize=7)
ax.set_ylabel("Event recall")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7, frameon=False)
ax.grid(axis="x", visible=False)
save(fig, "FigF_event_recall_by_type")

# Fig G: PRABE training curves (seed 0, every user)
fig, ax = plt.subplots(figsize=(5.2, 3.0))
cols = [BLUE, ORANGE, AQUA, "#f2a600", "#6a4ce2"]
for c, u in zip(cols, USERS):
    rr = next(x for x in runs if x["method"] == "PRABE" and x["user"] == u and x["seed"] == 0)
    if "val_loss" not in rr["extra"]:
        continue
    ax.plot(rr["extra"]["val_loss"], color=c, lw=1.5, label=u.replace("User_", ""))
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Early-stopping loss (MSE)")
ax.legend(fontsize=7, frameon=False, ncol=2)
save(fig, "FigG_training_curves")

print("\nTables ->", TABLE_PATH, "\nFigures ->", FIG_PATH)
