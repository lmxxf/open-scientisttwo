"""Baseline Vanilla RALI (Zhao et al., ICLR 2026, arXiv:2510.11369):
Global CLS + Patch-Mean Contrastive Text-Anchor Alignment.
"""
import numpy as np


def run_rali_iqa(bundle, config=None):
    cfg = config or {}
    alpha_cls = float(cfg.get("alpha_cls", 0.6))
    ridge = float(cfg.get("ridge", 1.5))
    temp = float(cfg.get("temperature", 0.25))

    T_anc = np.asarray(bundle["text_anchors"], dtype=float)  # K x d_t
    anc_scores = np.asarray(bundle["anchor_scores"], dtype=float)  # K
    tr = bundle["train"]
    X_cls = tr["cls_tokens"]
    X_mean = np.mean(tr["patch_tokens"], axis=1)
    X_global = alpha_cls * X_cls + (1.0 - alpha_cls) * X_mean
    y_mos = tr["mos"]

    # Map training MOS to soft Gaussian target weights over the K ordered RL text anchors
    dists = (y_mos[:, None] - anc_scores[None, :]) ** 2
    w_anc = np.exp(-dists / (2.0 * 0.15 ** 2))
    w_anc /= np.sum(w_anc, axis=1, keepdims=True) + 1e-12
    Y_target = w_anc @ T_anc  # N x d_t

    # Fit linear visual-to-text representation projector W: d_v -> d_t
    d_v = X_global.shape[1]
    W = np.linalg.solve(X_global.T @ X_global + ridge * np.eye(d_v), X_global.T @ Y_target)
    T_norm = T_anc / (np.linalg.norm(T_anc, axis=1, keepdims=True) + 1e-12)

    predictions = {}
    for d_name, ds in bundle["eval_datasets"].items():
        ec = ds["cls_tokens"]
        ep = ds["patch_tokens"]
        eg = alpha_cls * ec + (1.0 - alpha_cls) * np.mean(ep, axis=1)
        z_emb = eg @ W
        z_norm = z_emb / (np.linalg.norm(z_emb, axis=1, keepdims=True) + 1e-12)
        logits = (z_norm @ T_norm.T) / max(temp, 1e-4)
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
        scores = probs @ anc_scores

        # Naive patch scoring via same entangled projector
        p_emb = ep @ W
        p_norm = p_emb / (np.linalg.norm(p_emb, axis=-1, keepdims=True) + 1e-12)
        p_logits = (p_norm @ T_norm.T) / max(temp, 1e-4)
        p_logits -= np.max(p_logits, axis=-1, keepdims=True)
        p_probs = np.exp(p_logits)
        p_probs /= np.sum(p_probs, axis=-1, keepdims=True) + 1e-12
        patch_scores = np.sum(p_probs * anc_scores[None, None, :], axis=-1)

        predictions[d_name] = {
            "quality_scores": scores,
            "quality_embeddings": z_emb,
            "patch_quality_scores": patch_scores,
        }
    return predictions
