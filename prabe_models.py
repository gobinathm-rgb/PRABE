"""Model builders and a common train/score routine for PRABE v2 and baselines."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from prabe_common import PRABE_CFG


def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def build_prabe(seq_len, n_feat, units=64, latent=32, dropout=0.2, lr=1e-3, weights=None):
    """PRABE LSTM autoencoder exactly as described in the paper (linear output)."""
    inp = keras.Input((seq_len, n_feat))
    x = layers.LSTM(units, return_sequences=True, name="encoder_lstm1")(inp)
    x = layers.Dropout(dropout)(x)
    z = layers.LSTM(latent, name="encoder_lstm2")(x)
    x = layers.RepeatVector(seq_len, name="bottleneck")(z)
    x = layers.LSTM(latent, return_sequences=True, name="decoder_lstm1")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(units, return_sequences=True, name="decoder_lstm2")(x)
    out = layers.TimeDistributed(layers.Dense(n_feat), name="output_reconstruction")(x)
    m = keras.Model(inp, out, name="PRABE")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=weighted_mse(weights))
    return m


def build_ae_mlp(seq_len, n_feat, latent=32, lr=1e-3):
    """Dense autoencoder on the flattened sequence (no recurrence)."""
    d = seq_len * n_feat
    inp = keras.Input((seq_len, n_feat))
    x = layers.Flatten()(inp)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(latent, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(d)(x)
    out = layers.Reshape((seq_len, n_feat))(x)
    m = keras.Model(inp, out, name="AE_MLP")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return m


def build_lstm_ad(seq_len, n_feat, units=64, lr=1e-3):
    """Prediction-based LSTM-AD (Malhotra et al. 2015 style): predict the last window."""
    inp = keras.Input((seq_len - 1, n_feat))
    x = layers.LSTM(units, return_sequences=True)(inp)
    x = layers.LSTM(units)(x)
    out = layers.Dense(n_feat)(x)
    m = keras.Model(inp, out, name="LSTM_AD")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return m


def weighted_mse(weights):
    if weights is None:
        return "mse"
    w = tf.constant(np.asarray(weights, dtype="float32"))

    def loss(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred) * w, axis=-1)
    return loss


def fit(model, X_tr, Y_tr, X_es, Y_es, cfg=PRABE_CFG, epochs=None, verbose=0):
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"],
                                        restore_best_weights=True)]
    h = model.fit(X_tr, Y_tr, validation_data=(X_es, Y_es), epochs=epochs or cfg["max_epochs"],
                  batch_size=cfg["batch_size"], shuffle=True, callbacks=cb, verbose=verbose)
    return dict(epochs_run=len(h.history["loss"]),
                best_epoch=int(np.argmin(h.history["val_loss"]) + 1),
                best_val_loss=float(np.min(h.history["val_loss"])),
                loss=[float(v) for v in h.history["loss"]],
                val_loss=[float(v) for v in h.history["val_loss"]])


def recon_score(model, X, weights=None):
    R = model.predict(X, verbose=0, batch_size=256)
    se = (X - R) ** 2
    if weights is not None:
        se = se * np.asarray(weights)[None, None, :]
    return se.mean(axis=(1, 2))


def lstm_ad_score(model, X):
    P = model.predict(X[:, :-1], verbose=0, batch_size=256)
    return ((X[:, -1] - P) ** 2).mean(axis=1)


# ---- classical baselines on the flattened sequence ------------------------
def classical_scores(kind, X_tr, X_eval_list, seed=0):
    f = lambda A: A.reshape(len(A), -1)
    if kind == "IsolationForest":
        m = IsolationForest(n_estimators=200, random_state=seed).fit(f(X_tr))
        return [-m.score_samples(f(A)) for A in X_eval_list]
    if kind == "OC-SVM":
        m = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(f(X_tr))
        return [-m.decision_function(f(A)) for A in X_eval_list]
    if kind == "PCA":
        m = PCA(n_components=0.95, random_state=seed).fit(f(X_tr))
        return [((f(A) - m.inverse_transform(m.transform(f(A)))) ** 2).mean(axis=1)
                for A in X_eval_list]
    raise ValueError(kind)
