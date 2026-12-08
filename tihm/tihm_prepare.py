# %% [markdown]
# # TIHM real-world validation -- data preparation
#
# Dataset: TIHM (Palermo et al., Scientific Data 2023; Zenodo 10.5281/zenodo.7622128, CC BY 4.0).
# 56 people living with dementia, Apr-Jun 2019, passive motion/door sensors at 8 locations,
# under-mattress sleep sensor (17 residents), daily physiology and day-level clinical labels.
#
# Pre-specified design (fixed before any model was run):
# * 15-min windows (96/day); features = event count per location (8) + sin/cos time (2).
#   Optional sleep modality (residents with a sleep mat): mean heart rate, mean respiratory
#   rate and fraction of minutes in bed per window (missing -> 0, in-bed fraction 0).
# * Physiology readings are NOT model inputs: five of the six label types are alerts raised
#   on those readings, so using them would be circular.
# * Residents with >= 35 activity days and >= 7 training days. Chronological split per resident:
#   first 60% of days = fitting period, last 40% = test period.
#   In the fitting period only days without agitation and with >= 50 events are used
#   (physiology-threshold alerts are not behavioural, so those days stay):
#   last 7 -> calibration, previous 3 -> early stopping, the rest -> training.
# * Targets per test day: agitation (primary, behavioural) and any label (secondary).
#
# Usage: python tihm_prepare.py /path/to/TIHM_Dataset/Dataset

# %%
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/TIHM_Dataset/Dataset")
OUT = Path(__file__).resolve().parent / "data_tihm"
OUT.mkdir(exist_ok=True)

LOCATIONS = ["Bathroom", "Bedroom", "Kitchen", "Hallway", "Lounge",
             "Fridge Door", "Front Door", "Back Door"]
ACT_FEATS = ["n_" + l.lower().replace(" ", "_") for l in LOCATIONS]
TIME_FEATS = ["time_sin", "time_cos"]
SLEEP_FEATS = ["sleep_hr_mean", "sleep_rr_mean", "in_bed_frac"]
MIN_DAYS, FIT_FRAC, N_CAL, N_ES, MIN_EVENTS, MIN_TRAIN = 35, 0.6, 7, 3, 50, 7

# %%
A = pd.read_csv(SRC / "Activity.csv", parse_dates=["date"])
L = pd.read_csv(SRC / "Labels.csv", parse_dates=["date"])
S = pd.read_csv(SRC / "Sleep.csv", parse_dates=["date"])
D = pd.read_csv(SRC / "Demographics.csv")
for X in (A, L, S):
    X["day"] = X["date"].dt.floor("D")
    X["win"] = X["date"].dt.hour * 4 + X["date"].dt.minute // 15

summary = []
for pid, g in A.groupby("patient_id"):
    days = np.array(sorted(g["day"].unique()))
    if len(days) < MIN_DAYS:
        continue
    nd = len(days)
    # ---- 15-min activity counts -------------------------------------------
    di = {d: i for i, d in enumerate(days)}
    X = np.zeros((nd, 96, len(LOCATIONS) + 2 + len(SLEEP_FEATS)), "float32")
    li = g["location_name"].map({l: k for k, l in enumerate(LOCATIONS)})
    np.add.at(X, (g["day"].map(di).values, g["win"].values, li.values), 1.0)
    ang = 2 * np.pi * (np.arange(96) * 15 + 7.5) / 1440
    X[:, :, 8] = np.sin(ang)[None]
    X[:, :, 9] = np.cos(ang)[None]
    # ---- sleep mat (if any) -----------------------------------------------
    s = S[(S.patient_id == pid) & S["day"].isin(days)]
    has_sleep = len(s) > 0
    if has_sleep:
        agg = s.groupby(["day", "win"]).agg(hr=("heart_rate", "mean"), rr=("respiratory_rate", "mean"),
                                           n=("heart_rate", "size")).reset_index()
        d_i, w_i = agg["day"].map(di).values, agg["win"].values
        X[d_i, w_i, 10] = agg["hr"].fillna(0).values
        X[d_i, w_i, 11] = agg["rr"].fillna(0).values
        X[d_i, w_i, 12] = np.minimum(agg["n"].values / 15.0, 1.0)
    # ---- day labels -----------------------------------------------------------
    lp = L[L.patient_id == pid]
    agit = np.isin(days, lp.loc[lp.type == "Agitation", "day"].unique()).astype(int)
    anyl = np.isin(days, lp["day"].unique()).astype(int)
    n_events = X[:, :, :8].sum(axis=(1, 2))
    # ---- chronological split ---------------------------------------------------
    split = np.array(["test"] * nd, dtype=object)
    n_fit = int(nd * FIT_FRAC)
    split[:n_fit] = "excluded"                       # agitation or near-empty fitting days
    ok = [i for i in range(n_fit) if agit[i] == 0 and n_events[i] >= MIN_EVENTS]
    for i in ok[-N_CAL:]:
        split[i] = "cal"
    for i in ok[-(N_CAL + N_ES):-N_CAL]:
        split[i] = "es"
    for i in ok[:-(N_CAL + N_ES)]:
        split[i] = "train"
    if (split == "train").sum() < MIN_TRAIN:
        print(f"skip {pid}: only {(split == 'train').sum()} training days")
        continue
    np.savez_compressed(OUT / f"{pid}.npz", X=X, days=days.astype("datetime64[D]").astype(str),
                        split=split.astype(str), agitation=agit, any_label=anyl, n_events=n_events,
                        has_sleep=has_sleep,
                        feature_names=np.array(ACT_FEATS + TIME_FEATS + SLEEP_FEATS))
    dem = D[D.patient_id == pid]
    summary.append(dict(patient_id=pid, days=nd, train=(split == "train").sum(),
                        es=(split == "es").sum(), cal=(split == "cal").sum(),
                        test=(split == "test").sum(), excluded=(split == "excluded").sum(),
                        agit_test=int(agit[split == "test"].sum()),
                        anylabel_test=int(anyl[split == "test"].sum()), has_sleep=has_sleep,
                        age=dem["age"].iloc[0] if len(dem) else "", sex=dem["sex"].iloc[0] if len(dem) else ""))

summ = pd.DataFrame(summary)
summ.to_csv(OUT / "tihm_residents.csv", index=False)
print(summ.to_string())
print(f"\n{len(summ)} residents | test days {summ.test.sum()} | agitation test days "
      f"{summ.agit_test.sum()} in {(summ.agit_test > 0).sum()} residents | any-label test days "
      f"{summ.anylabel_test.sum()} | with sleep mat {summ.has_sleep.sum()}")
