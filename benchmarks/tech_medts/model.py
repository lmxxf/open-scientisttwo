"""Baseline Vanilla TeCh / CoTAR (Yu et al., ICLR 2026 Oral, arXiv:2602.18473):
Centralized Core Token Aggregation-Redistribution over channel-patched medical time series.
"""
import numpy as np


def _extract_cotar_features(X, patch_len=16):
    # X: (N, C, T) -> per-channel z-score normalization
    Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
    N, C, T = Xn.shape
    n_patches = T // patch_len
    Xp = Xn[:, :, :n_patches * patch_len].reshape(N, C, n_patches, patch_len)
    core_token = np.mean(Xp, axis=1)
    redistributed = Xp - core_token[:, None, :, :]
    feat_core_mean = np.mean(core_token, axis=1)
    feat_core_std = np.std(core_token, axis=1)
    feat_chan_energy = np.mean(redistributed ** 2, axis=(2, 3))
    return np.hstack([feat_core_mean, feat_core_std, feat_chan_energy])


def run_tech_medts(bundle, config=None):
    cfg = config or {}
    ridge = float(cfg.get("ridge", 2.0))
    label_smooth = float(cfg.get("label_smoothing", 0.05))
    patch_len = int(cfg.get("patch_len", 16))

    outputs = {}
    for c_name, cohort in bundle["cohorts"].items():
        K = cohort["num_classes"]
        Phi_tr = _extract_cotar_features(cohort["X_train"], patch_len=patch_len)
        Phi_ev = _extract_cotar_features(cohort["X_eval"], patch_len=patch_len)
        mu = np.mean(Phi_tr, axis=0, keepdims=True)
        sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
        Phi_tr = np.hstack([(Phi_tr - mu) / sd, np.ones((len(Phi_tr), 1))])
        Phi_ev = np.hstack([(Phi_ev - mu) / sd, np.ones((len(Phi_ev), 1))])

        Y_oh = np.eye(K)[cohort["y_train"]]
        Y_sm = (1.0 - label_smooth) * Y_oh + (label_smooth / float(K))
        W = np.linalg.solve(Phi_tr.T @ Phi_tr + ridge * np.eye(Phi_tr.shape[1]), Phi_tr.T @ Y_sm)
        logits = Phi_ev @ W
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
        outputs[c_name] = {"probs": probs}
    return outputs
