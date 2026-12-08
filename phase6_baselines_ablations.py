# %% [markdown]
# # Phase 6 (v2): Baselines, personalisation test and ablations
#
# Every method below uses **the same users, days, splits, scaler rule,
# sequences and calibration days** as PRABE, so the comparison in the paper is fair.
#
# | Group | Methods |
# |---|---|
# | Classical one-class baselines (flattened 2-h sequence) | Isolation Forest, One-Class SVM, PCA reconstruction |
# | Deep baselines | AE-MLP (dense autoencoder, no recurrence), LSTM-AD (prediction-based) |
# | Personalisation test | Pooled LSTM-AE with per-user threshold, pooled with population threshold, pooled + per-user fine-tuning |
# | Ablations of PRABE | L = 1, 4, 12; bottleneck 16, 64; drop each modality; clinically weighted loss |
#
# Run all parts:  `python phase6_baselines_ablations.py all`
# or one part:    `python phase6_baselines_ablations.py baselines|personal|ablations`

# %%
import sys
import time
import numpy as np
from tensorflow import keras
from prabe_common import (USERS, SEEDS, FEATURES, MODALITIES, CLINICAL_FEATURES, PRABE_CFG,
                          load_user, fit_scaler, make_split_sequences, save_run, MinMax, SCORE_PATH,
                          split_mask, claim)
from prabe_models import (set_seed, build_prabe, build_ae_mlp, build_lstm_ad, fit,
                          recon_score, lstm_ad_score, classical_scores)
from phase5_prabe_training import run_prabe

L = PRABE_CFG["seq_len"]
ABLATION_SEEDS = SEEDS        # 3 seeds, as in the main comparison


def user_sequences(user, cols=FEATURES, seq_len=L, scaler=None):
    data = load_user(user)
    sc = scaler or fit_scaler(data, cols)
    return {s: make_split_sequences(data, s, sc, cols, seq_len) for s in ("train", "es", "cal", "test")}

# %% [markdown]
# ## A. Baselines

# %%
def run_baselines():
    for user in USERS:
        S = user_sequences(user)
        for kind in ("IsolationForest", "OC-SVM", "PCA"):
            seeds = SEEDS if kind == "IsolationForest" else [0]   # SVM / PCA are deterministic
            for seed in seeds:
                t0 = time.time()
                tr = np.concatenate([S["train"]["X"], S["es"]["X"]])
                cal, test = classical_scores(kind, tr, [S["cal"]["X"], S["test"]["X"]], seed)
                S["test"]["scores"] = test
                save_run(kind, user, seed, L, cal, S["cal"]["end_min"], S["test"])
                print(f"{kind:16s} {user:14s} s{seed}  {time.time() - t0:.1f}s")
        for seed in SEEDS:
            t0 = time.time()
            set_seed(seed)
            m = build_ae_mlp(L, len(FEATURES), PRABE_CFG["latent"])
            h = fit(m, S["train"]["X"], S["train"]["X"], S["es"]["X"], S["es"]["X"])
            S["test"]["scores"] = recon_score(m, S["test"]["X"])
            save_run("AE-MLP", user, seed, L, recon_score(m, S["cal"]["X"]), S["cal"]["end_min"],
                     S["test"], h)
            set_seed(seed)
            m = build_lstm_ad(L, len(FEATURES))
            tr, es = S["train"]["X"], S["es"]["X"]
            h = fit(m, tr[:, :-1], tr[:, -1], es[:, :-1], es[:, -1])
            S["test"]["scores"] = lstm_ad_score(m, S["test"]["X"])
            save_run("LSTM-AD", user, seed, L, lstm_ad_score(m, S["cal"]["X"]), S["cal"]["end_min"],
                     S["test"], h)
            print(f"AE-MLP + LSTM-AD  {user:14s} s{seed}  {time.time() - t0:.1f}s")

# %% [markdown]
# ## B. Personalisation test
# Is a per-user model actually needed? A single LSTM-AE (same architecture as
# PRABE) is trained on the pooled training days of all five users, with a pooled
# scaler, and compared with PRABE under a per-user and a population threshold.

# %%
def run_personalisation():
    datas = {u: load_user(u) for u in USERS}
    col_idx = [list(datas[USERS[0]]["feature_names"]).index(c) for c in FEATURES]
    pooled_train = np.concatenate([d["X"][split_mask(d["day"], "train")][:, col_idx]
                                   for d in datas.values()])
    psc = MinMax().fit(pooled_train)
    S = {u: {s: make_split_sequences(datas[u], s, psc, FEATURES, L)
             for s in ("train", "es", "cal", "test")} for u in USERS}
    Xtr = np.concatenate([S[u]["train"]["X"] for u in USERS])
    Xes = np.concatenate([S[u]["es"]["X"] for u in USERS])
    for seed in SEEDS:
        t0 = time.time()
        set_seed(seed)
        pooled = build_prabe(L, len(FEATURES), PRABE_CFG["units"], PRABE_CFG["latent"],
                             PRABE_CFG["dropout"], PRABE_CFG["lr"])
        h = fit(pooled, Xtr, Xtr, Xes, Xes)
        print(f"pooled model s{seed}: {h['epochs_run']} epochs, {time.time() - t0:.0f}s")
        cal_all = {u: recon_score(pooled, S[u]["cal"]["X"]) for u in USERS}
        pop_cal = np.concatenate(list(cal_all.values()))
        pop_end = np.concatenate([S[u]["cal"]["end_min"] for u in USERS])
        for u in USERS:
            S[u]["test"]["scores"] = recon_score(pooled, S[u]["test"]["X"])
            save_run("Pooled-AE (user threshold)", u, seed, L, cal_all[u], S[u]["cal"]["end_min"],
                     S[u]["test"], h)
            save_run("Pooled-AE (population threshold)", u, seed, L, pop_cal, pop_end,
                     S[u]["test"], h)
            # fine-tune the pooled model on this user's own training days
            ft = keras.models.clone_model(pooled)
            ft.set_weights(pooled.get_weights())
            ft.compile(optimizer=keras.optimizers.Adam(3e-4), loss="mse")
            hf = fit(ft, S[u]["train"]["X"], S[u]["train"]["X"], S[u]["es"]["X"], S[u]["es"]["X"],
                     cfg=dict(PRABE_CFG, patience=5), epochs=30)
            S[u]["test"]["scores"] = recon_score(ft, S[u]["test"]["X"])
            save_run("Pooled + fine-tune", u, seed, L, recon_score(ft, S[u]["cal"]["X"]),
                     S[u]["cal"]["end_min"], S[u]["test"], hf)
        print(f"personalisation s{seed} done, {time.time() - t0:.0f}s")

# %% [markdown]
# ## C. Ablations of PRABE

# %%
ABLATIONS = {
    "PRABE L=1":  dict(seq_len=1),
    "PRABE L=4":  dict(seq_len=4),
    "PRABE L=12": dict(seq_len=12),
    "PRABE B=16": dict(latent=16),
    "PRABE B=64": dict(latent=64),
    "PRABE -wearable":      dict(cols=[c for c in FEATURES if c not in MODALITIES["wearable"]]),
    "PRABE -sensor events": dict(cols=[c for c in FEATURES if c not in MODALITIES["sensor_events"]]),
    "PRABE -environment":   dict(cols=[c for c in FEATURES if c not in MODALITIES["environment"]]),
    "PRABE -time":          dict(cols=[c for c in FEATURES if c not in MODALITIES["time"]]),
    "PRABE-W (clinical weights)": dict(weights=[2.0 if c in CLINICAL_FEATURES else 1.0
                                                for c in FEATURES]),
}


def run_ablations(only=None):
    for i, (name, kw) in enumerate(ABLATIONS.items()):
        if only is not None and i not in only:
            continue
        for user in USERS:
            for seed in ABLATION_SEEDS:
                if (SCORE_PATH / f"{name}__{user}__s{seed}.npz").exists():
                    continue                       # already done (resume support)
                if not claim(SCORE_PATH / f"{name}__{user}__s{seed}"):
                    continue                       # another worker has this run
                t0 = time.time()
                run_prabe(user, seed, method=name, **kw)
                print(f"{name:28s} {user:14s} s{seed}  {time.time() - t0:.0f}s")

# %%
if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("baselines", "all"):
        run_baselines()
    if part in ("personal", "all"):
        run_personalisation()
    if part in ("ablations", "all"):
        only = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
        run_ablations(only)
