"""Vanilla TS-RAG baseline: top-K cosine retrieval blended with linear trend extrapolation (arXiv:2503.07649)."""
import numpy as np


def forecast(case, config=None):
    cfg = config or {}
    x = np.asarray(case["query"], dtype=float)
    keys = np.asarray(case["bank_keys"], dtype=float)
    vals = np.asarray(case["bank_vals"], dtype=float)
    L = len(x)
    H = int(case["horizon"])
    top_k = max(1, min(len(keys), int(cfg.get("top_k", 5))))
    blend = float(cfg.get("retrieval_blend", 0.7))

    mu_x = float(np.mean(x))
    std_x = float(np.std(x)) + 1e-6
    x_norm = (x - mu_x) / std_x

    mu_k = np.mean(keys, axis=1, keepdims=True)
    std_k = np.std(keys, axis=1, keepdims=True) + 1e-6
    k_norm = (keys - mu_k) / std_k

    sims = (k_norm @ x_norm) / (np.linalg.norm(k_norm, axis=1) * (np.linalg.norm(x_norm) + 1e-8) + 1e-8)
    idx = np.argsort(sims)[-top_k:]
    v_norm = (vals[idx, :H] - mu_k[idx]) / std_k[idx]
    retrieved = mu_x + std_x * np.mean(v_norm, axis=0)

    t_hist = np.arange(L, dtype=float)
    t_mean = 0.5 * (L - 1)
    t_centered = t_hist - t_mean
    denom = float(np.dot(t_centered, t_centered)) + 1e-12
    slope = float(np.dot(t_centered, x - mu_x)) / denom
    intercept = mu_x - slope * t_mean
    t_fut = np.arange(L, L + H, dtype=float)
    linear_trend = intercept + slope * t_fut

    return blend * retrieved + (1.0 - blend) * linear_trend
