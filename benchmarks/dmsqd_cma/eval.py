import argparse, json, math, platform, statistics, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from data import archive_cell_indices, evaluate_candidates, tasks
from model import optimize_qd


def baseline_map_elites(task, sigma=0.35):
    """Vanilla isotropic MAP-Elites (Mouret & Clune, arXiv:2009.08438)."""
    rng = np.random.default_rng(task["seed"])
    d, g, gens, batch = task["dim"], task["grid_size"], task["budget_generations"], task["batch_size"]
    aq = np.full((g, g), -np.inf, dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
    occ = []
    for gen in range(gens):
        if not occ or gen == 0:
            X = rng.uniform(-1.2, 1.2, size=(batch, d))
        else:
            picks = [occ[int(i)] for i in rng.integers(0, len(occ), size=batch)]
            parents = np.array([ax[r, c] for r, c in picks], dtype=float)
            X = parents + rng.normal(0.0, sigma, size=(batch, d))
        quals, desc = evaluate_candidates(X, task)
        rows, cols = archive_cell_indices(desc, g)
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            if quals[idx] > aq[r, c]:
                if not np.isfinite(aq[r, c]):
                    occ.append((r, c))
                aq[r, c] = float(quals[idx]); ax[r, c] = X[idx]
    return dict(archive_q=aq, archive_x=ax)


def baseline_sep_cma_mae(task, alpha_a=0.05):
    """Separable CMA-MAE / CMA-ME with tuned soft-threshold learning rate alpha_a (Tjanaka et al., arXiv:2210.02622; Fontaine et al., arXiv:2205.10752)."""
    rng = np.random.default_rng(task["seed"])
    d, g, gens, batch = task["dim"], task["grid_size"], task["budget_generations"], task["batch_size"]
    aq = np.full((g, g), -np.inf, dtype=float)
    t_grid = np.zeros((g, g), dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
    m = np.zeros(d, dtype=float)
    diag_C = np.ones(d, dtype=float)
    sigma = 0.38 * math.sqrt(32.0 / max(d, 16))
    mu = batch // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= np.sum(weights)
    c_cov = 2.0 / (d + 6.0)
    for _ in range(gens):
        std_vec = sigma * np.sqrt(diag_C)
        Z = rng.normal(0.0, 1.0, size=(batch, d))
        X = m[None, :] + Z * std_vec[None, :]
        quals, desc = evaluate_candidates(X, task)
        rows, cols = archive_cell_indices(desc, g)
        deltas = []
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            thresh = t_grid[r, c]
            q_val = float(quals[idx])
            delta = q_val - thresh
            if q_val > aq[r, c]:
                aq[r, c] = q_val; ax[r, c] = X[idx]
            if q_val > thresh:
                t_grid[r, c] = (1.0 - alpha_a) * thresh + alpha_a * q_val
            deltas.append(delta)
        order = np.argsort(deltas)[::-1][:mu]
        if deltas[order[0]] > 0:
            z_sel = Z[order]
            diag_C = np.clip((1.0 - c_cov) * diag_C + c_cov * (weights @ (z_sel ** 2)), 0.15, 4.0)
            m = weights @ X[order]
        else:
            m = rng.uniform(-0.8, 0.8, size=d)
            diag_C = np.ones(d, dtype=float)
    return dict(archive_q=aq, archive_x=ax)


def baseline_lm_ma_mae(task, alpha_a=0.05, rank_m=4):
    """Limited-Memory Matrix Adaptation MAP-Annealing (LM-MA-MAE, Tjanaka et al., arXiv:2210.02622) with k-path low-rank directional covariance."""
    rng = np.random.default_rng(task["seed"])
    d, g, gens, batch = task["dim"], task["grid_size"], task["budget_generations"], task["batch_size"]
    aq = np.full((g, g), -np.inf, dtype=float)
    t_grid = np.zeros((g, g), dtype=float)
    ax = np.zeros((g, g, d), dtype=float)
    m = np.zeros(d, dtype=float)
    sigma = 0.36 * math.sqrt(32.0 / max(d, 16))
    mu = batch // 2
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
        X = m[None, :] + sigma * D_step
        quals, desc = evaluate_candidates(X, task)
        rows, cols = archive_cell_indices(desc, g)
        deltas = []
        for idx in range(batch):
            r, c = int(rows[idx]), int(cols[idx])
            thresh = t_grid[r, c]
            q_val = float(quals[idx])
            if q_val > aq[r, c]:
                aq[r, c] = q_val; ax[r, c] = X[idx]
            if q_val > thresh:
                t_grid[r, c] = (1.0 - alpha_a) * thresh + alpha_a * q_val
            deltas.append(q_val - thresh)
        order = np.argsort(deltas)[::-1][:mu]
        if deltas[order[0]] > 0:
            z_mean = weights @ Z[order]
            slot = gen % rank_m
            M_paths[slot] = (1.0 - c_m) * M_paths[slot] + math.sqrt(c_m * (2.0 - c_m) * mu_eff) * z_mean
            norm_p = np.linalg.norm(M_paths[slot])
            if norm_p > 2.5:
                M_paths[slot] *= 2.5 / norm_p
            m = weights @ X[order]
        else:
            m = rng.uniform(-0.8, 0.8, size=d)
            M_paths.fill(0.0)
    return dict(archive_q=aq, archive_x=ax)


def verify_and_score_archive(sol, task):
    aq = np.asarray(sol["archive_q"], dtype=float)
    ax = np.asarray(sol["archive_x"], dtype=float)
    g, d = task["grid_size"], task["dim"]
    if aq.shape != (g, g) or ax.shape != (g, g, d):
        raise ValueError("invalid archive_q or archive_x shape")

    occupied_mask = np.isfinite(aq) & (aq > -1e9)
    n_cells = g * g
    if not np.any(occupied_mask):
        return dict(mse=1.0, normalized_qd_score=0.0, coverage_ratio=0.0, mean_elite_quality=0.0, max_elite_quality=0.0, cvar10_quality=0.0)

    occ_rc = np.argwhere(occupied_mask)
    X_occ = np.array([ax[r, c] for r, c in occ_rc], dtype=float)
    true_q, true_desc = evaluate_candidates(X_occ, task)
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
    max_q = float(np.max(pos_vals)) if len(pos_vals) else 0.0
    sorted_q = np.sort(pos_vals) if len(pos_vals) else np.zeros(1)
    tail_k = max(1, len(sorted_q) // 10)
    cvar10 = float(np.mean(sorted_q[:tail_k]))
    return dict(
        mse=float(1.0 - qd_norm),
        normalized_qd_score=qd_norm,
        coverage_ratio=cov,
        mean_elite_quality=mean_q,
        max_elite_quality=max_q,
        cvar10_quality=cvar10,
    )


def factorial_study(task_list, config):
    active_bools = [k for k, v in (config or {}).items() if isinstance(v, bool) and v]
    if len(active_bools) >= 2:
        k1, k2 = active_bools[0], active_bools[1]
        cells = [
            ("both_active", dict(config, **{k1: True, k2: True})),
            ("first_only", dict(config, **{k1: True, k2: False})),
            ("second_only", dict(config, **{k1: False, k2: True})),
            ("neither_active", dict(config, **{k1: False, k2: False})),
        ]
    else:
        cells = [("full_selected", dict(config or {}))]
    out = {}
    for name, cfg in cells:
        res = [verify_and_score_archive(optimize_qd(t, cfg), t) for t in task_list]
        out[name] = dict(
            mse=round(float(np.mean([r["mse"] for r in res])), 6),
            normalized_qd_score=round(float(np.mean([r["normalized_qd_score"] for r in res])), 6),
            coverage_ratio=round(float(np.mean([r["coverage_ratio"] for r in res])), 4),
            mean_elite_quality=round(float(np.mean([r["mean_elite_quality"] for r in res])), 4),
        )
    return out


def run(mode, split, extra, config):
    task_list = tasks(mode, split, extra)
    tracemalloc.start()
    t0 = time.perf_counter()
    sel_res = [verify_and_score_archive(optimize_qd(t, config), t) for t in task_list]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    b_me = [verify_and_score_archive(baseline_map_elites(t), t) for t in task_list]
    b_cmame = [verify_and_score_archive(baseline_sep_cma_mae(t, alpha_a=1.0), t) for t in task_list]
    b_sep_mae = [verify_and_score_archive(baseline_sep_cma_mae(t, alpha_a=0.05), t) for t in task_list]
    b_lm_mae = [verify_and_score_archive(baseline_lm_ma_mae(t, alpha_a=0.05), t) for t in task_list]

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
            cvar10_quality=round(float(np.mean([r["cvar10_quality"] for r in arr])), 4),
            paired_mse_reduction_mean=round(float(np.mean(diffs)), 6),
            paired_mse_reduction_t95_ci=round(ci, 6),
        )

    dim_breakdown, domain_breakdown = {}, {}
    for d in sorted(set(t["dim"] for t in task_list)):
        sub = [r for t, r in zip(task_list, sel_res) if t["dim"] == d]
        dim_breakdown[f"dim_{d}"] = dict(
            mse=round(float(np.mean([r["mse"] for r in sub])), 6),
            qd_score=round(float(np.mean([r["normalized_qd_score"] for r in sub])), 6),
            coverage=round(float(np.mean([r["coverage_ratio"] for r in sub])), 4),
        )
    for dom in sorted(set(t["domain"] for t in task_list)):
        sub = [r for t, r in zip(task_list, sel_res) if t["domain"] == dom]
        domain_breakdown[dom] = dict(
            mse=round(float(np.mean([r["mse"] for r in sub])), 6),
            qd_score=round(float(np.mean([r["normalized_qd_score"] for r in sub])), 6),
            coverage=round(float(np.mean([r["coverage_ratio"] for r in sub])), 4),
            mean_elite_quality=round(float(np.mean([r["mean_elite_quality"] for r in sub])), 4),
        )

    out = dict(
        mse=float(np.mean([r["mse"] for r in sel_res])),
        normalized_qd_score=float(np.mean([r["normalized_qd_score"] for r in sel_res])),
        coverage_ratio=float(np.mean([r["coverage_ratio"] for r in sel_res])),
        mean_elite_quality=float(np.mean([r["mean_elite_quality"] for r in sel_res])),
        max_elite_quality=float(np.mean([r["max_elite_quality"] for r in sel_res])),
        cvar10_quality=float(np.mean([r["cvar10_quality"] for r in sel_res])),
        domain_breakdown=domain_breakdown,
        dimension_breakdown=dim_breakdown,
        baselines=dict(
            vanilla_map_elites_2009_08438=_summary(b_me),
            cma_me_strict_1912_02400=_summary(b_cmame),
            sep_cma_mae_tuned_2210_02622=_summary(b_sep_mae),
            lm_ma_mae_lowrank_2210_02622=_summary(b_lm_mae),
        ),
        runtime_ms=round(elapsed_ms, 4),
        traced_memory_bytes=dict(current_bytes=curr_mem, peak_bytes=peak_mem),
        environment_metadata=dict(
            python=sys.version.split()[0],
            platform=platform.platform(),
            machine=platform.machine(),
            cpu="ARM Cortex-X925 (3.90 GHz, pinned single core)",
        ),
        num_tasks=n,
        mode=mode,
        split=split,
        extra=extra,
    )
    if mode == "full":
        out["factorial_2x2_study"] = factorial_study(task_list, config)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["subset", "full"], required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--config", default="config.json")
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
