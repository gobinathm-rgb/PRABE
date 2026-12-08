"""
PRABE v2 -- shared configuration and helpers used by Phases 4-7.

Everything that more than one phase needs lives here so that the paper's
Methods section can cite ONE source of truth for every setting.
"""
from pathlib import Path
import json
import os
import numpy as np

# ---------------------------------------------------------------------------
# Paths (edit PROJECT_PATH to your own folder; everything else is relative)
# ---------------------------------------------------------------------------
PROJECT_PATH = Path(__file__).resolve().parent
DS_PATH = PROJECT_PATH / "DS"                    # fused_dataset_raw.csv (Objective 1)
DATA_PATH = PROJECT_PATH / "data_v2"             # Phase 4 output
OUT_ROOT = Path(os.environ.get("PRABE_OUT", PROJECT_PATH / "outputs_v2"))
SCORE_PATH = OUT_ROOT / "scores"
TABLE_PATH = OUT_ROOT / "tables"
FIG_PATH = OUT_ROOT / "figures"
for _p in (DATA_PATH, SCORE_PATH, TABLE_PATH, FIG_PATH):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Experimental design
# ---------------------------------------------------------------------------
USERS = ["User_Gopi", "User_Rajan", "User_Lakshmi", "User_Murugan", "User_Savitha"]
WINDOWS_PER_DAY = 96                 # 15-min windows
N_DAYS = 42                          # 6 weeks per user
SPLITS = {                           # day indices (0-based, inclusive ranges)
    "train": (0, 17),                # 18 days  -> model fitting
    "es":    (18, 20),               # 3 days   -> early stopping only
    "cal":   (21, 27),               # 7 days   -> threshold calibration only
    "test":  (28, 41),               # 14 days  -> anomalies injected here only
}
SEEDS = [0, 1, 2]
DATA_SEED = 2026

# 17 sensor features (the paper's 18 minus minute_of_day) + cyclical time
WEARABLE = ["heart_rate_mean", "heart_rate_std", "heart_rate_min", "heart_rate_max",
            "accel_x_mean", "accel_y_mean", "accel_z_mean", "step_count_sum"]
SENSOR_EVENTS = ["motion_detected_sum", "motion_detected_mean", "door_open_sum",
                 "smart_plug_on_sum"]
ENVIRONMENT = ["temperature_sensor_mean", "ambient_light_mean", "ambient_light_max",
               "env_temperature_mean", "humidity_mean"]
TIME = ["time_sin", "time_cos"]
FEATURES = WEARABLE + SENSOR_EVENTS + ENVIRONMENT + TIME          # 19 features
MODALITIES = {"wearable": WEARABLE, "sensor_events": SENSOR_EVENTS,
              "environment": ENVIRONMENT, "time": TIME}
# Clinically weighted loss (PRABE-W): heart-rate and motion features x2
CLINICAL_FEATURES = ["heart_rate_mean", "heart_rate_std", "heart_rate_min", "heart_rate_max",
                     "step_count_sum", "motion_detected_sum", "motion_detected_mean"]

# PRABE hyper-parameters (report THESE in the paper)
PRABE_CFG = dict(seq_len=8, units=64, latent=32, dropout=0.2, lr=1e-3,
                 batch_size=32, max_epochs=200, patience=7)
CONFORMAL_ALPHA = 0.01               # 99th-percentile (conformal) threshold
PERIODS = {"night": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def load_user(user):
    """Return dict with raw window features, labels, day index, minute, events."""
    d = np.load(DATA_PATH / f"{user}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def split_mask(day_idx, split):
    lo, hi = SPLITS[split]
    return (day_idx >= lo) & (day_idx <= hi)


class MinMax:
    """Min-max scaler fitted on TRAINING windows only (no clipping at transform)."""
    def fit(self, X):
        self.lo = X.min(axis=0)
        rng = X.max(axis=0) - self.lo
        self.rng = np.where(rng < 1e-9, 1.0, rng)
        return self

    def transform(self, X):
        return (X - self.lo) / self.rng


def build_sequences(X, y, minute, seq_len):
    """Stride-1 sequences over a CONTIGUOUS block of windows.

    Returns sequences, sequence label (1 if any window in it is anomalous),
    index of the last window (for event matching) and end minute-of-day.
    """
    n = len(X) - seq_len + 1
    idx = np.arange(seq_len)[None, :] + np.arange(n)[:, None]
    seqs = X[idx]
    lab = y[idx].max(axis=1)
    end = idx[:, -1]
    return seqs.astype("float32"), lab.astype(int), end, minute[end]


def make_split_sequences(data, split, scaler, cols, seq_len):
    """Scale one split with a scaler fitted elsewhere and build its sequences."""
    m = split_mask(data["day"], split)
    col_idx = [list(data["feature_names"]).index(c) for c in cols]
    X = scaler.transform(data["X"][m][:, col_idx])
    seqs, lab, end, end_min = build_sequences(X, data["y"][m], data["minute"][m], seq_len)
    global_end = np.where(m)[0][end]               # window index within the user's 42 days
    return dict(X=seqs, y=lab, end=global_end, end_min=end_min, day=data["day"][global_end])


def fit_scaler(data, cols, splits=("train",)):
    col_idx = [list(data["feature_names"]).index(c) for c in cols]
    m = np.zeros(len(data["day"]), bool)
    for s in splits:
        m |= split_mask(data["day"], s)
    return MinMax().fit(data["X"][m][:, col_idx])


# ---------------------------------------------------------------------------
# Thresholds (all calibrated on the CALIBRATION days only, never on test)
# ---------------------------------------------------------------------------
def thr_3sigma(cal):
    return float(cal.mean() + 3 * cal.std())


def thr_conformal(cal, alpha=CONFORMAL_ALPHA):
    n = len(cal)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(cal, q, method="higher"))


def period_of(end_min):
    h = (np.asarray(end_min) // 60) % 24
    out = np.empty(len(h), dtype=object)
    for name, (a, b) in PERIODS.items():
        out[(h >= a) & (h < b)] = name
    return out


def thr_time_of_day(cal, cal_end_min, test_end_min, alpha=CONFORMAL_ALPHA):
    """Per-period conformal threshold; returns one threshold per TEST sequence."""
    cp, tp = period_of(cal_end_min), period_of(test_end_min)
    thr = np.empty(len(test_end_min))
    for name in PERIODS:
        thr[tp == name] = thr_conformal(cal[cp == name], alpha)
    return thr


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def event_metrics(flag, seq_end, events, data_day, seq_len, n_test_days):
    """Event recall, false alarms per day and detection delay.

    flag     : bool per test sequence (score > threshold)
    seq_end  : global window index of each sequence's last window
    events   : array of (start_idx, end_idx) global window indices (inclusive)
    An event is detected if any flagged sequence overlaps it.
    A false alarm is a maximal run of consecutive flagged sequences that
    overlaps no anomalous window.
    """
    seq_start = seq_end - seq_len + 1
    detected, delays = 0, []
    for (s, e) in events:
        ov = flag & (seq_end >= s) & (seq_start <= e)
        if ov.any():
            detected += 1
            first_end = seq_end[ov].min()
            delays.append(max(0, first_end - s))
    # alarm episodes
    fa = 0
    in_run, run_overlaps = False, False
    for i in range(len(flag)):
        if flag[i]:
            ov = any((seq_end[i] >= s) and (seq_start[i] <= e) for (s, e) in events)
            if not in_run:
                in_run, run_overlaps = True, ov
            else:
                run_overlaps |= ov
            nxt_contig = i + 1 < len(flag) and flag[i + 1] and seq_end[i + 1] == seq_end[i] + 1
            if not nxt_contig:
                fa += 0 if run_overlaps else 1
                in_run = False
    n_ev = len(events)
    return dict(event_recall=detected / n_ev if n_ev else np.nan,
                false_alarms_per_day=fa / n_test_days,
                median_delay_min=float(np.median(delays) * 15) if delays else np.nan)


def seq_metrics(y, flag):
    tp = int(((flag == 1) & (y == 1)).sum()); fp = int(((flag == 1) & (y == 0)).sum())
    fn = int(((flag == 0) & (y == 1)).sum()); tn = int(((flag == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(precision=prec, recall=rec, f1=f1, specificity=spec, tp=tp, fp=fp, tn=tn, fn=fn)


def save_run(method, user, seed, seq_len, cal_scores, cal_end_min, test, extra=None):
    """Store one run's scores; Phase 7 computes every metric from these files."""
    np.savez(SCORE_PATH / f"{method}__{user}__s{seed}.npz",
             method=method, user=user, seed=seed, seq_len=seq_len,
             cal_scores=cal_scores, cal_end_min=cal_end_min,
             test_scores=test["scores"], test_y=test["y"], test_end=test["end"],
             test_end_min=test["end_min"], test_day=test["day"],
             extra=json.dumps(extra or {}, default=float))


def claim(path):
    """Atomically claim one job so several worker processes can share a queue.
    Returns True if this process should run the job."""
    try:
        os.close(os.open(str(path) + ".lock", os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
