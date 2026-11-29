"""Laplacian Temporal Sparse Autoencoder baseline (Bhalla et al., arXiv:2511.05541)."""
import numpy as np


def _normalize_columns(D):
    return D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)


def _encode_laplacian_ista(X, D, lam, gamma, iters):
    lip = float(np.linalg.norm(D, ord=2) ** 2) + 4.0 * max(0.0, gamma) + 1e-6
    step = 0.92 / lip
    Z = np.maximum(0.0, X @ D) * 0.25
    T = Z.shape[0]
    for _ in range(iters):
        grad = (Z @ D.T - X) @ D
        if gamma > 0.0 and T > 1:
            lap = np.zeros_like(Z)
            if T > 2:
                lap[1:-1] = 2.0 * Z[1:-1] - Z[:-2] - Z[2:]
            lap[0] = Z[0] - Z[1]
            lap[-1] = Z[-1] - Z[-2]
            grad = grad + gamma * lap
        Z = np.maximum(0.0, Z - step * grad - step * lam)
    return Z


def run_tsae(bundle, config=None):
    cfg = config or {}
    lam = float(cfg.get("l1_penalty", 0.12))
    gamma = float(cfg.get("temporal_smoothness", 0.12))
    iters = max(1, int(cfg.get("ista_iterations", 24)))
    dict_steps = max(0, int(cfg.get("dict_steps", 4)))
    dict_lr = float(cfg.get("dict_lr", 0.30))

    D = _normalize_columns(np.asarray(bundle["D_init"], dtype=float).copy())
    train_sequences = bundle["train_sequences"]

    for _ in range(dict_steps):
        G = np.zeros_like(D)
        H_diag = np.full(D.shape[1], 1e-2, dtype=float)
        inner_iters = max(6, iters // 2)
        for X_raw in train_sequences:
            X = np.asarray(X_raw, dtype=float)
            Z = _encode_laplacian_ista(X, D, lam, gamma, inner_iters)
            G += (X - Z @ D.T).T @ Z
            H_diag += np.sum(Z ** 2, axis=0)
        D = _normalize_columns(D + dict_lr * (G / H_diag[None, :]))

    reconstructions = []
    latents = []
    for X_raw in bundle["eval_sequences"]:
        X = np.asarray(X_raw, dtype=float)
        Z = _encode_laplacian_ista(X, D, lam, gamma, iters)
        reconstructions.append(Z @ D.T)
        latents.append(Z)

    return {
        "D_est": D,
        "reconstructions": reconstructions,
        "latents": latents,
    }
