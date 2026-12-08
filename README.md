# PRABE: Personalised Threshold Calibration of a Recurrent Autoencoder for Behavioral Anomaly Detection in Older Adults' Smart Homes

Code for the paper by **Gobinath M** and **Ayyasamy S** (School of Computer Science and Engineering,
Vellore Institute of Technology, Vellore, India), submitted to *IEEE Access*.

PRABE is an LSTM sequence autoencoder that learns what a normal 2-hour stretch of an older
resident's day looks like across 19 wearable, ambient, environmental and time features, and raises
an alert when the reconstruction error exceeds a conformal threshold calibrated on that resident's
own normal days. The paper's main finding is that the **model can be shared across residents but
the threshold should be personal**.

Every number in the paper's tables and figures is computed by these scripts from saved scores;
nothing is typed by hand.

## Contents

| File | What it does | Paper section |
|---|---|---|
| `phase4_data_generation.py` | Generates the simulated dataset: 5 residents × 42 days, 59 injected anomaly events | III-B to III-D |
| `phase5_prabe_training.py` | Trains PRABE per resident (3 seeds) and saves anomaly scores | III-E, V-A |
| `phase6_baselines_ablations.py` | Five baselines, pooled-model (personalisation) experiment and ablations | IV-B to IV-E |
| `phase7_evaluation.py` | Thresholds, metrics, bootstrap tests; writes all simulation tables and figures | IV-F, IV-G, V-A to V-H |
| `methods_figures.py` | Draws Fig. 1 (pipeline) and Fig. 2 (architecture) | III |
| `prabe_common.py` | Shared settings (`PRABE_CFG`), scaling, sequences, paths | — |
| `prabe_models.py` | PRABE, AE-MLP and LSTM-AD model definitions and training loop | — |
| `DS/fused_dataset_raw.csv` | Template day (96 × 15-minute windows) the generator samples from | III-B |
| `tihm/` | Real-world validation on the open TIHM dataset (see `tihm/README.md`) | IV-H, V-I |

Each `.py` script is also provided as a Jupyter notebook (`.ipynb`) with the same cells.

## Requirements

Tested with Python 3.13, TensorFlow 2.22 (Keras), scikit-learn 1.9.1, NumPy 2.5.3,
pandas 3.0.5 and matplotlib 3.11. Everything runs on a standard CPU; no GPU is needed.

```
pip install -r requirements.txt
```

## Reproducing the simulation results

```
python phase4_data_generation.py            # ~5 s       -> data_v2/
python phase5_prabe_training.py             # ~25 min    -> outputs_v2/scores/  (5 residents × 3 seeds)
python phase6_baselines_ablations.py all    #             -> outputs_v2/scores/  (baselines, pooled model, ablations)
python phase7_evaluation.py                 #             -> outputs_v2/tables/, outputs_v2/figures/
python methods_figures.py                   # Fig. 1 and Fig. 2
```

Phase 6 can be split across processes to save time: run
`python phase6_baselines_ablations.py baselines`, `... personal`, `... ablations 0,1,2,3,4` and
`... ablations 5,6,7,8,9` in parallel. Runs that are already finished are skipped, so an interrupted
job can simply be restarted.

All settings (architecture, training, sequence length, threshold level, seeds) are defined once in
`PRABE_CFG` in `prabe_common.py`. The data generator uses the fixed random seed 2026, so the dataset
is regenerated exactly.

To check the results without retraining, download the dataset and saved scores from Zenodo
(link below), place them in `data_v2/` and `outputs_v2/scores/`, and run only
`phase7_evaluation.py`.

## Real-world validation (TIHM)

The `tihm/` folder applies PRABE and the baselines to the open TIHM dataset of 56 people living with
dementia (Palermo et al., *Scientific Data* 10:606, 2023). TIHM is not redistributed here: download
it from Zenodo (doi:10.5281/zenodo.7622128, CC BY 4.0) and follow `tihm/README.md`.

## Data availability

- Simulated dataset and saved scores: Zenodo, https://doi.org/10.5281/zenodo.XXXXXXX (CC BY 4.0)
- TIHM dataset: Zenodo, https://doi.org/10.5281/zenodo.7622128 (CC BY 4.0)

## Citation

If you use this code or the simulated dataset, please cite:

```
Gobinath M and Ayyasamy S, "PRABE: Personalised Threshold Calibration of a Recurrent Autoencoder
for Behavioral Anomaly Detection in Older Adults' Smart Homes," IEEE Access (under review), 2026.
```

## License

Code: MIT License (see `LICENSE`). Simulated dataset: CC BY 4.0.
