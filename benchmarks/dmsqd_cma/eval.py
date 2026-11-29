import argparse
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
from data import evaluate_oracle, make_public_task, tasks
from model import optimize_qd
from public_api import archive_cell_indices


def baseline_map_elites(task, sigma=0.35):
    rng = np.random.default_rng(task["seed"])
    d, g, gens, batch = task["dim"], task["grid_size"], task["budget_generations"], task["batch_size"]
    lb, ub = task["lower_bound"], task["upper_bound"]
    aq = np.full((g, g), -np.inf, dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
    occ = []
    for gen in range(gens):
        if not occ or gen == 0:
            X = rng.uniform(-1.2, 1.2, size=(batch, d))
        else:
            picks = [occ[int(i)] for i in rng.integers(0, len(occ), size=batch)]
            parents = np.array([ax[r, c] for r, c in picks], dtype=float)
            X = np.clip(parents + rng.normal(0.0, sigma, size=(batch, d)), lb, ub)
        quals, desc = task["evaluate_fn"](X)
        rows, cols = archive_cell_indices(desc, g)
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            if quals[idx] > aq[r, c]:
                if not np.isfinite(aq[r, c]):
                    occ.append((r, c))
                aq[r, c] = float(quals[idx])
                ax[r, c] = X[idx]
    return dict(archive_q=aq, archive_x=ax)


def baseline_sep_cma_mae(task, archive_lr=0.05, sigma_scale=0.38):
    rng = np.random.default_rng(int(task["seed"]))
    d = int(task["dim"])
    g = int(task["grid_size"])
    gens = int(task["budget_generations"])
    batch = int(task["batch_size"])
    lb = float(task["lower_bound"])
    ub = float(task["upper_bound"])
    evaluate_fn = task["evaluate_fn"]
    sigma = sigma_scale * math.sqrt(32.0 / max(d, 16))

    aq = np.full((g, g), -np.inf, dtype=float)
    t_grid = np.zeros((g, g), dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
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
            thresh = t_grid[r, c]
            q_val = float(quals[idx])
            deltas[idx] = q_val - thresh
            if q_val > aq[r, c]:
                aq[r, c] = q_val
                ax[r, c] = X[idx]
            if q_val > thresh:
                t_grid[r, c] = (1.0 - archive_lr) * thresh + archive_lr * q_val
        order = np.argsort(deltas)[::-1][:mu]
        if deltas[order[0]] > 0.0:
            z_sel = Z[order]
            diag_cov = np.clip((1.0 - c_cov) * diag_cov + c_cov * (weights @ (z_sel ** 2)), 0.15, 4.0)
            mean = np.clip(weights @ X[order], lb, ub)
        else:
            mean = rng.uniform(0.32 * lb, 0.32 * ub, size=d)
            diag_cov = np.ones(d, dtype=float)
    return dict(archive_q=aq, archive_x=ax)


def baseline_lm_ma_mae(task, archive_lr=0.05, rank_m=4):
    rng = np.random.default_rng(task["seed"])
    d, g, gens, batch = task["dim"], task["grid_size"], task["budget_generations"], task["batch_size"]
    lb, ub = task["lower_bound"], task["upper_bound"]
    aq = np.full((g, g), -np.inf, dtype=float)
    t_grid = np.zeros((g, g), dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
    m = np.zeros(d, dtype=float)
    sigma = 0.36 * math.sqrt(32.0 / max(d, 16))
    mu = max(1, batch // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    mu_eff = 1.0 / float(np.sum(weights ** 2))
    M_paths = np.zeros((rank_m, d), dtype=float)
    c_m = 2.0 / (d + 4.0)
    for gen in range(gens):
        Z = rng.normal(0.0, 1.0, size=(batch, d))
        D_step = Z.copy()
        active_k = min(gen, rank_m)
        for j in range(active_k):
            pj = M_paths[j]
            D_step += 0.28 * np.outer(D_step @ pj, pj)
        X = np.clip(m[None, :] + sigma * D_step, lb, ub)
        quals, desc = task["evaluate_fn"](X)
        rows, cols = archive_cell_indices(desc, g)
        deltas = []
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            thresh = t_grid[r, c]
            q_val = float(quals[idx])
            if q_val > aq[r, c]:
                aq[r, c] = q_val
                ax[r, c] = X[idx]
            if q_val > thresh:
                t_grid[r, c] = (1.0 - archive_lr) * thresh + archive_lr * q_val
            deltas.append(q_val - thresh)
        order = np.argsort(deltas)[::-1][:mu]
        if deltas[order[0]] > 0:
            z_mean = weights @ Z[order]
            slot = gen % rank_m
            M_paths[slot] = (1.0 - c_m) * M_paths[slot] + math.sqrt(c_m * (2.0 - c_m) * mu_eff) * z_mean
            norm_p = np.linalg.norm(M_paths[slot])
            if norm_p > 2.5:
                M_paths[slot] *= 2.5 / norm_p
            m = np.clip(weights @ X[order], lb, ub)
        else:
            m = rng.uniform(-0.8, 0.8, size=d)
            M_paths.fill(0.0)
    return dict(archive_q=aq, archive_x=ax)


def verify_and_score_archive(sol, oracle):
    aq = np.asarray(sol["archive_q"], dtype=float)
    ax = np.asarray(sol["archive_x"], dtype=float)
    g, d = oracle["grid_size"], oracle["dim"]
    if aq.shape != (g, g) or ax.shape != (g, g, d):
        raise ValueError("invalid archive_q or archive_x shape")
    if not np.isfinite(ax).all():
        raise ValueError("nonfinite archive_x values")

    occupied_mask = np.isfinite(aq) & (aq > -1e9)
    n_cells = g * g
    if not np.any(occupied_mask):
        return dict(
            mse=1.0,
            normalized_qd_score=0.0,
            coverage_ratio=0.0,
            mean_elite_quality=0.0,
        )

    occ_rc = np.argwhere(occupied_mask)
    X_occ = np.array([ax[r, c] for r, c in occ_rc], dtype=float)
    true_q, true_desc = evaluate_oracle(X_occ, oracle)
    true_r, true_c = archive_cell_indices(true_desc, g)

    verified_grid = np.zeros((g, g), dtype=float)
    for idx in range(len(occ_rc)):
        tr, tc = int(true_r[idx]), int(true_c[idx])
        q_val = float(true_q[idx])
        if q_val > verified_grid[tr, tc]:
            verified_grid[tr, tc] = q_val

    pos_vals = verified_grid[verified_grid > 0.0]
    qd_norm = float(np.sum(verified_grid) / float(n_cells))
    cov = float(len(pos_vals) / float(n_cells))
    mean_q = float(np.mean(pos_vals)) if len(pos_vals) else 0.0
    return dict(
        mse=float(1.0 - qd_norm),
        normalized_qd_score=qd_norm,
        coverage_ratio=cov,
        mean_elite_quality=mean_q,
    )


def run(mode, split, extra, config):
    pairs = tasks(mode, split, extra)
    t0 = time.perf_counter()
    sel_res = [verify_and_score_archive(optimize_qd(pub_t, config), orc) for pub_t, orc in pairs]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    b_me = [verify_and_score_archive(baseline_map_elites(make_public_task(orc)), orc) for _, orc in pairs]
    b_cmame = [verify_and_score_archive(baseline_sep_cma_mae(make_public_task(orc), archive_lr=1.0), orc) for _, orc in pairs]
    b_sep_mae = [verify_and_score_archive(baseline_sep_cma_mae(make_public_task(orc), archive_lr=0.05), orc) for _, orc in pairs]
    b_lm_mae = [verify_and_score_archive(baseline_lm_ma_mae(make_public_task(orc), archive_lr=0.05), orc) for _, orc in pairs]

    n = len(sel_res)
    t_crit = 2.1314 if n == 16 else 3.1824

    def _summary(arr):
        mses = [r["mse"] for r in arr]
        diffs = [b - s for b, s in zip(mses, [x["mse"] for x in sel_res])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n)) if n > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(float(np.mean(mses)), 6),
            normalized_qd_score=round(float(np.mean([r["normalized_qd_score"] for r in arr])), 6),
            coverage_ratio=round(float(np.mean([r["coverage_ratio"] for r in arr])), 4),
            mean_elite_quality=round(float(np.mean([r["mean_elite_quality"] for r in arr])), 4),
            paired_delta_mean=round(float(np.mean(diffs)), 6),
            paired_delta_t95_ci=round(ci, 6),
        )

    normalized_qd_score = float(np.mean([r["normalized_qd_score"] for r in sel_res]))
    return dict(
        mse=float(1.0 - normalized_qd_score),
        normalized_qd_score=normalized_qd_score,
        coverage_ratio=float(np.mean([r["coverage_ratio"] for r in sel_res])),
        mean_elite_quality=float(np.mean([r["mean_elite_quality"] for r in sel_res])),
        baselines=dict(
            map_elites=_summary(b_me),
            cma_me=_summary(b_cmame),
            sep_cma_mae=_summary(b_sep_mae),
            lm_ma_mae=_summary(b_lm_mae),
        ),
        runtime_ms=round(elapsed_ms, 4),
        num_tasks=n,
        mode=mode,
        split=split,
        extra=extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["subset", "full"], required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--config", default="config.json")
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
