"""Separable CMA-MAE baseline optimizer (Tjanaka et al., arXiv:2210.02622; arXiv:2601.01082)."""
import math
import numpy as np
from public_api import archive_cell_indices


def optimize_qd(task, config=None):
    cfg = config or {}
    rng = np.random.default_rng(int(task["seed"]))
    d = int(task["dim"])
    g = int(task["grid_size"])
    gens = int(task["budget_generations"])
    batch = int(task["batch_size"])
    lb = float(task["lower_bound"])
    ub = float(task["upper_bound"])
    evaluate_fn = task["evaluate_fn"]

    archive_lr = float(cfg.get("archive_lr", 0.05))
    sigma_scale = float(cfg.get("sigma_scale", 0.38))
    sigma = sigma_scale * math.sqrt(32.0 / max(d, 16))

    archive_q = np.full((g, g), -np.inf, dtype=float)
    threshold_grid = np.zeros((g, g), dtype=float)
    archive_x = np.zeros((g, g, d), dtype=float)

    mean = np.zeros(d, dtype=float)
    diag_cov = np.ones(d, dtype=float)
    mu = max(1, batch // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    c_cov = 2.0 / (d + 6.0)

    for _ in range(gens):
        std_vec = sigma * np.sqrt(diag_cov)
        Z = rng.normal(0.0, 1.0, size=(batch, d))
        X = np.clip(mean[None, :] + Z * std_vec[None, :], lb, ub)
        quals, desc = evaluate_fn(X)
        rows, cols = archive_cell_indices(desc, g)

        deltas = np.empty(batch, dtype=float)
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            thresh = threshold_grid[r, c]
            q_val = float(quals[idx])
            deltas[idx] = q_val - thresh
            if q_val > archive_q[r, c]:
                archive_q[r, c] = q_val
                archive_x[r, c] = X[idx]
            if q_val > thresh:
                threshold_grid[r, c] = (1.0 - archive_lr) * thresh + archive_lr * q_val

        order = np.argsort(deltas)[::-1][:mu]
        if deltas[order[0]] > 0.0:
            z_sel = Z[order]
            diag_cov = np.clip((1.0 - c_cov) * diag_cov + c_cov * (weights @ (z_sel ** 2)), 0.15, 4.0)
            mean = np.clip(weights @ X[order], lb, ub)
        else:
            mean = rng.uniform(0.32 * lb, 0.32 * ub, size=d)
            diag_cov = np.ones(d, dtype=float)

    return {
        "archive_q": archive_q,
        "archive_x": archive_x,
    }
