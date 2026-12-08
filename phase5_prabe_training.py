# %% [markdown]
# # Phase 5 (v2): PRABE training, per user, 3 seeds
#
# * Scaler fitted on each user's **training days only** (no test leakage, no clipping).
# * Early stopping on 3 separate normal days (`es`), so the calibration days
#   used for thresholds are never seen during training.
# * Settings below are the ones to report in the paper (Table "Training configuration").

# %%
import os
import time
import numpy as np
from prabe_common import (USERS, SEEDS, FEATURES, PRABE_CFG, load_user, fit_scaler,
                          make_split_sequences, save_run, save_json, TABLE_PATH, SCORE_PATH, claim)
from prabe_models import set_seed, build_prabe, fit, recon_score

print("PRABE configuration:", PRABE_CFG)
print("Features (%d):" % len(FEATURES), FEATURES)

# %%
def run_prabe(user, seed, cols=FEATURES, seq_len=PRABE_CFG["seq_len"],
              latent=PRABE_CFG["latent"], weights=None, method="PRABE"):
    data = load_user(user)
    sc = fit_scaler(data, cols)
    S = {s: make_split_sequences(data, s, sc, cols, seq_len) for s in ("train", "es", "cal", "test")}
    set_seed(seed)
    m = build_prabe(seq_len, len(cols), PRABE_CFG["units"], latent,
                    PRABE_CFG["dropout"], PRABE_CFG["lr"], weights)
    hist = fit(m, S["train"]["X"], S["train"]["X"], S["es"]["X"], S["es"]["X"])
    cal = recon_score(m, S["cal"]["X"], weights)
    S["test"]["scores"] = recon_score(m, S["test"]["X"], weights)
    train_scores = recon_score(m, S["train"]["X"], weights)
    hist.update(n_params=int(m.count_params()), n_train=len(S["train"]["X"]),
                train_scores_mean=float(train_scores.mean()))
    save_run(method, user, seed, seq_len, cal, S["cal"]["end_min"], S["test"], hist)
    return m, hist

# %%
if __name__ == "__main__":
    log = []
    for user in USERS:
        for seed in SEEDS:
            if not claim(SCORE_PATH / f"PRABE__{user}__s{seed}"):
                continue                           # another worker has this run
            t0 = time.time()
            _, h = run_prabe(user, seed)
            h_short = {k: h[k] for k in ("epochs_run", "best_epoch", "best_val_loss", "n_params", "n_train")}
            log.append(dict(user=user, seed=seed, seconds=round(time.time() - t0, 1), **h_short))
            print(log[-1])
    save_json(log, TABLE_PATH / f"phase5_training_log_{os.getpid()}.json")
