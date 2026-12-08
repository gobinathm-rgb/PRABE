# PRABE v2 — corrected experimental pipeline

This folder replaces Phases 4–7 of the original Objective 2 code. Every number
in the paper's results tables and figures should come from `phase7_evaluation.py`
output files, nothing typed by hand.

## How to run

```
pip install tensorflow scikit-learn pandas matplotlib scipy
python phase4_data_generation.py            # ~5 s   -> data_v2/
python phase5_prabe_training.py             # ~25 min (15 runs) -> outputs_v2/scores/
python phase6_baselines_ablations.py all    # baselines, personalisation, ablations
python phase7_evaluation.py                 # tables -> outputs_v2/tables, figures -> outputs_v2/figures
```

Each `.py` file is also provided as a Jupyter notebook (`.ipynb`) with the same cells.
Put the Objective 1 file `fused_dataset_raw.csv` in `DS/`. For the final paper run,
set `ABLATION_SEEDS = SEEDS` in Phase 6 so ablations also use 3 seeds.

## What was fixed (maps to the code audit)

| Audit item | Fix |
|---|---|
| One synthetic day | 42 days × 5 users, with jittered timings, weekends, visitors, skipped walks |
| Users = noise on Gopi's day | Five distinct routines (wake time, exercise, naps, meals, medication, mobility, HR) |
| `np.clip` destroyed 4 features | No clipping anywhere; scaler fitted on training days only |
| `minute_of_day` linear | `time_sin`, `time_cos` |
| Anomalies at wrong times, erased | Six anomaly types in raw units at the right time of day, 45 min–3 h long |
| One sequence labelled per anomaly | Window labels; any sequence overlapping an anomalous window is anomalous |
| Anomalies from the training period | Anomalies only on test days 28–41 |
| Threshold calibrated on early-stopping data | Separate days: train 0–17, early stop 18–20, calibration 21–27, test 28–41 |
| Placeholder baselines / Table 7 / ablations | Real baselines and ablations trained on identical splits |
| Synthetic labels in Phase 7 | Removed; metrics computed from saved scores and true labels only |
| Paper text vs code mismatch | One config (`PRABE_CFG` in `prabe_common.py`) — copy it into the paper |

## Settings to report in the paper

| Setting | Value |
|---|---|
| Input | 19 features per 15-min window (8 wearable, 4 ambient events, 5 environmental, sin/cos time) |
| Sequence | L = 8 windows (2 h), stride 1 |
| Architecture | LSTM 64 → Dropout 0.2 → LSTM 32 → RepeatVector 8 → LSTM 32 → Dropout 0.2 → LSTM 64 → TimeDistributed Dense 19 (linear) |
| Training | Adam lr 1e-3, MSE, batch 32, ≤ 100 epochs, early stopping patience 7 (restore best) on 3 held-out normal days |
| Scaling | Min–max fitted on each user's 18 training days only |
| Threshold | Main: conformal 99th percentile of calibration-day errors (α = 0.01). Also reported: μ + 3σ, and per-period (night/morning/afternoon/evening) conformal |
| Seeds | 0, 1, 2 |

## Metrics (all in Phase 7)

* Sequence level: ROC-AUC, **PR-AUC** (headline: anomalies are rare), precision, recall, F1, specificity.
* Event level: **event recall** (an event counts as detected if any flagged sequence overlaps it),
  **false alarms per day** (alert episodes that overlap no anomaly), median detection delay.
* Uncertainty: paired day-block bootstrap (1,000 resamples of the 14 test days per user),
  95% CI and p-value for each method's difference from PRABE.

## What the synthetic data is (state this honestly in the paper)

The generator samples each window from per-activity statistics of the Objective 1
template day, with clock-driven environment. Three template values were corrected
because the template used uniform noise: door openings during sleep (0.1/window),
smart-plug minutes during sleep (0.5/window), Exercise heart rate (102 ± 4 bpm).
Anomaly signatures and magnitudes are design choices listed in Phase 4 (Section 4);
cite clinical sources for them, and add at least one real public dataset before
submitting to a Q1 venue.
