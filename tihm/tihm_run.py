# %% [markdown]
# # TIHM real-world validation -- PRABE and baselines (one model per resident)
#
# Same PRABE architecture and hyper-parameters as the synthetic study (L = 8, 64-32 LSTM AE,
# dropout 0.2, Adam 1e-3, batch 32, <= 100 epochs, patience 7, seed 0), same baselines.
# Sequences are built within each day (89 stride-1 sequences per day).
# Day score (pre-specified) = mean of the top 10% sequence scores of that day.
#
# Usage: python tihm_run.py [shard_index n_shards]

# %%
import os
import sys
import json
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prabe_common import MinMax, PRABE_CFG, claim                                      # noqa: E402
from prabe_models import (set_seed, build_prabe, build_ae_mlp, build_lstm_ad, fit,  # noqa: E402
                          recon_score, lstm_ad_score, classical_scores)

DATA = HERE / "data_tihm"
OUT = HERE / "outputs_tihm" / "scores"
OUT.mkdir(parents=True, exist_ok=True)
L = PRABE_CFG["seq_len"]
SEED = 0
TOP_FRAC = 0.10
BASE_COLS = list(range(10))          # 8 location counts + sin/cos time
SLEEP_COLS = list(range(13))         # + sleep HR, RR, in-bed fraction


def day_sequences(Xd, cols, scaler):
    """Xd: (n_days, 96, F) -> (n_days, 89, L, len(cols)) scaled sequences."""
    Z = scaler.transform(Xd[:, :, cols].reshape(-1, len(cols))).reshape(len(Xd), 96, len(cols))
    idx = np.arange(L)[None, :] + np.arange(96 - L + 1)[:, None]
    return Z[:, idx].astype("float32")


def day_score(seq_scores, n_days):
    s = np.sort(seq_scores.reshape(n_days, -1), axis=1)[:, ::-1]
    k = max(1, int(round(TOP_FRAC * s.shape[1])))
    return s[:, :k].mean(axis=1)


def flat(S):
    return S.reshape(-1, L, S.shape[-1])


def save(method, pid, r, cal, test, extra=None):
    m = r["split"] == "test"
    np.savez(OUT / f"{method}__{pid}.npz", method=method, pid=pid, cal=cal, test=test,
             agitation=r["agitation"][m], any_label=r["any_label"][m], days=r["days"][m],
             n_events=r["n_events"][m], extra=json.dumps(extra or {}, default=float))


def run_resident(pid):
    r = dict(np.load(DATA / f"{pid}.npz", allow_pickle=True))
    sp = r["split"]
    X = r["X"]
    runs = [("", BASE_COLS)] + ([("+sleep", SLEEP_COLS)] if bool(r["has_sleep"]) else [])
    for tag, cols in runs:
        sc = MinMax().fit(X[sp == "train"][:, :, cols].reshape(-1, len(cols)))
        S = {k: day_sequences(X[sp == k], cols, sc) for k in ("train", "es", "cal", "test")}
        nd = {k: len(S[k]) for k in S}
        tr, es, ca, te = flat(S["train"]), flat(S["es"]), flat(S["cal"]), flat(S["test"])
        # ---- PRABE -------------------------------------------------------------
        t0 = time.time()
        set_seed(SEED)
        m = build_prabe(L, len(cols), PRABE_CFG["units"], PRABE_CFG["latent"],
                        PRABE_CFG["dropout"], PRABE_CFG["lr"])
        h = fit(m, tr, tr, es, es)
        h["seconds"] = time.time() - t0
        save("PRABE" + tag, pid, r, day_score(recon_score(m, ca), nd["cal"]),
             day_score(recon_score(m, te), nd["test"]), h)
        print(f"PRABE{tag:7s} {pid} epochs={h['epochs_run']} {h['seconds']:.0f}s", flush=True)
        if tag:
            continue                                  # sleep variant: PRABE only (ablation)
        # ---- deep baselines ------------------------------------------------------
        set_seed(SEED)
        m = build_ae_mlp(L, len(cols), PRABE_CFG["latent"])
        h = fit(m, tr, tr, es, es)
        save("AE-MLP", pid, r, day_score(recon_score(m, ca), nd["cal"]),
             day_score(recon_score(m, te), nd["test"]), h)
        set_seed(SEED)
        m = build_lstm_ad(L, len(cols))
        h = fit(m, tr[:, :-1], tr[:, -1], es[:, :-1], es[:, -1])
        save("LSTM-AD", pid, r, day_score(lstm_ad_score(m, ca), nd["cal"]),
             day_score(lstm_ad_score(m, te), nd["test"]), h)
        # ---- classical baselines (train + es days) ------------------------------
        for kind in ("IsolationForest", "OC-SVM", "PCA"):
            c, t = classical_scores(kind, np.concatenate([tr, es]), [ca, te], SEED)
            save(kind, pid, r, day_score(c, nd["cal"]), day_score(t, nd["test"]))
        # ---- simple daily heuristic: mean |z| of daily counts per location -----
        daily = X[:, :, :8].sum(axis=1)
        mu, sd = daily[sp == "train"].mean(0), daily[sp == "train"].std(0) + 1.0
        z = np.abs((daily - mu) / sd).mean(1)
        save("Daily-count z", pid, r, z[sp == "cal"], z[sp == "test"])
        print(f"baselines     {pid} {time.time() - t0:.0f}s total", flush=True)


if __name__ == "__main__":
    pids = sorted(p.stem for p in DATA.glob("*.npz"))
    if len(sys.argv) == 3:
        k, n = int(sys.argv[1]), int(sys.argv[2])
        pids = pids[k::n]
    for pid in pids:
        if (OUT / f"Daily-count z__{pid}.npz").exists():
            continue                                  # resume support
        if not claim(OUT / pid):
            continue                                  # another worker has this resident
        run_resident(pid)
