"""Vanilla RALI baseline (Zhao et al., arXiv:2510.11369)."""
import numpy as np


def run_rali_iqa(bundle, config=None):
    cfg = config or {}
    alpha_cls = float(cfg.get("alpha_cls", 0.6))
    ridge = float(cfg.get("ridge", 1.5))
    temp = float(cfg.get("temperature", 0.25))

    T_anc = np.asarray(bundle["text_anchors"], dtype=float)
    anc_scores = np.asarray(bundle["anchor_scores"], dtype=float)
    tr = bundle["train"]
    X_cls = np.asarray(tr["cls_tokens"], dtype=float)
    X_mean = np.mean(np.asarray(tr["patch_tokens"], dtype=float), axis=1)
    X_global = alpha_cls * X_cls + (1.0 - alpha_cls) * X_mean
    y_mos = np.asarray(tr["mos"], dtype=float)

    dists = (y_mos[:, None] - anc_scores[None, :]) ** 2
    w_anc = np.exp(-dists / (2.0 * 0.15 ** 2))
    w_anc /= np.sum(w_anc, axis=1, keepdims=True) + 1e-12
    Y_target = w_anc @ T_anc

    d_v = X_global.shape[1]
    W = np.linalg.solve(X_global.T @ X_global + ridge * np.eye(d_v), X_global.T @ Y_target)
    T_norm = T_anc / (np.linalg.norm(T_anc, axis=1, keepdims=True) + 1e-12)

    predictions = {}
    for d_name, ds in bundle["eval_datasets"].items():
        ec = np.asarray(ds["cls_tokens"], dtype=float)
        ep = np.asarray(ds["patch_tokens"], dtype=float)
        eg = alpha_cls * ec + (1.0 - alpha_cls) * np.mean(ep, axis=1)
        z_emb = eg @ W
        z_norm = z_emb / (np.linalg.norm(z_emb, axis=1, keepdims=True) + 1e-12)
        logits = (z_norm @ T_norm.T) / max(temp, 1e-4)
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
        scores = probs @ anc_scores
        predictions[d_name] = {"quality_scores": scores}
    return predictions
