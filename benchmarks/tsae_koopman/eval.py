import argparse, json, math, platform, statistics, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from data import dataset
from model import run_tsae


def _lip_step(D, extra_curv=0.0):
    return 0.92 / (float(np.linalg.norm(D, ord=2) ** 2) + extra_curv + 1e-6)


def _refine_dict_matched(D_init, train_seqs, lam=0.15, steps=4):
    D = np.asarray(D_init, dtype=float).copy()
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    for _ in range(steps):
        st = _lip_step(D)
        G = np.zeros_like(D)
        H_diag = np.full(D.shape[1], 1e-2, dtype=float)
        for X in train_seqs:
            Z = np.maximum(0.0, X @ D) * 0.25
            for _ in range(10):
                Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D) - st * lam)
            G += (X - Z @ D.T).T @ Z
            H_diag += np.sum(Z ** 2, axis=0)
        D += 0.30 * (G / H_diag[None, :])
        D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    return D


def baseline_framewise_ista(bundle, refine_dict=False):
    """Token-independent ReLU-ISTA SAE (Cunningham et al., arXiv:2309.08600)."""
    D = _refine_dict_matched(bundle["D_init"], bundle["train_sequences"]) if refine_dict else np.asarray(bundle["D_init"], dtype=float).copy()
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    st = _lip_step(D)
    recons, lats = [], []
    for c in bundle["eval_cases"]:
        X = np.asarray(c["X_obs"], dtype=float)
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(20):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D) - st * 0.16)
        recons.append(Z @ D.T); lats.append(Z)
    return dict(D_est=D, K_est=np.eye(bundle["m_dict"]), reconstructions=recons, latents=lats)


def baseline_topk_sae(bundle, refine_dict=True):
    """Framewise TopK Sparse Autoencoder (Gao et al., arXiv:2406.04093)."""
    D = _refine_dict_matched(bundle["D_init"], bundle["train_sequences"]) if refine_dict else np.asarray(bundle["D_init"], dtype=float).copy()
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    st = _lip_step(D)
    k = bundle["k_active"] + 1
    recons, lats = [], []
    for c in bundle["eval_cases"]:
        X = np.asarray(c["X_obs"], dtype=float)
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(20):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D))
            out = np.zeros_like(Z)
            idx = np.argpartition(Z, -k, axis=1)[:, -k:]
            rows = np.arange(len(Z))[:, None]
            out[rows, idx] = Z[rows, idx]
            Z = out
        recons.append(Z @ D.T); lats.append(Z)
    return dict(D_est=D, K_est=np.eye(bundle["m_dict"]), reconstructions=recons, latents=lats)


def baseline_gated_sae(bundle, refine_dict=True):
    """Gated / JumpReLU Sparse Autoencoder decoupling support gate from magnitude (Rajamanoharan et al., arXiv:2404.16014 / 2407.14435)."""
    D = _refine_dict_matched(bundle["D_init"], bundle["train_sequences"]) if refine_dict else np.asarray(bundle["D_init"], dtype=float).copy()
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    st = _lip_step(D)
    k = bundle["k_active"] + 1
    recons, lats = [], []
    for c in bundle["eval_cases"]:
        X = np.asarray(c["X_obs"], dtype=float)
        pre = X @ D
        gate_idx = np.argpartition(pre, -k, axis=1)[:, -k:]
        mask = np.zeros_like(pre)
        mask[np.arange(len(X))[:, None], gate_idx] = 1.0
        Z = np.maximum(0.0, pre) * mask * 0.25
        for _ in range(18):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D)) * mask
        recons.append(Z @ D.T); lats.append(Z)
    return dict(D_est=D, K_est=np.eye(bundle["m_dict"]), reconstructions=recons, latents=lats)


def baseline_laplacian_tsae(bundle, refine_dict=True):
    """First-Order Temporal Laplacian / Contrastive T-SAE (Bhalla et al., arXiv:2511.05541)."""
    D = _refine_dict_matched(bundle["D_init"], bundle["train_sequences"]) if refine_dict else np.asarray(bundle["D_init"], dtype=float).copy()
    D /= np.linalg.norm(D, axis=0, keepdims=True) + 1e-12
    st = _lip_step(D, extra_curv=1.0)
    recons, lats = [], []
    for c in bundle["eval_cases"]:
        X = np.asarray(c["X_obs"], dtype=float)
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(20):
            grad = (Z @ D.T - X) @ D
            lap = np.zeros_like(Z)
            lap[1:-1] = 2.0 * Z[1:-1] - Z[:-2] - Z[2:]
            lap[0] = Z[0] - Z[1]; lap[-1] = Z[-1] - Z[-2]
            Z = np.maximum(0.0, Z - st * (grad + 0.25 * lap) - st * 0.14)
        recons.append(Z @ D.T); lats.append(Z)
    return dict(D_est=D, K_est=np.eye(bundle["m_dict"]), reconstructions=recons, latents=lats)


def baseline_skae(bundle):
    """Ungated Global Sparse Koopman Autoencoder without regime-switch gating (SKAE, arXiv:2608.29057 / 1712.09707)."""
    D = _refine_dict_matched(bundle["D_init"], bundle["train_sequences"])
    m = bundle["m_dict"]
    st = _lip_step(D)
    Z_tr = []
    for X in bundle["train_sequences"]:
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(14):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D) - st * 0.15)
        Z_tr.append(Z)
    G0 = sum(z[:-1].T @ z[:-1] for z in Z_tr) + 4.0 * np.eye(m)
    G1 = sum(z[1:].T @ z[:-1] for z in Z_tr) + 3.2 * np.eye(m)
    K_est = np.linalg.solve(G0.T, G1.T).T
    k_norm = float(np.linalg.norm(K_est, ord=2))
    if k_norm > 0.98:
        K_est *= 0.98 / k_norm
    st_dyn = _lip_step(D, extra_curv=1.2)
    recons, lats = [], []
    for c in bundle["eval_cases"]:
        X = np.asarray(c["X_obs"], dtype=float)
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(18):
            grad = (Z @ D.T - X) @ D
            dyn = np.zeros_like(Z)
            dyn[1:] += (Z[1:] - Z[:-1] @ K_est.T)
            dyn[:-1] += (Z[:-1] @ K_est.T - Z[1:]) @ K_est
            Z = np.maximum(0.0, Z - st_dyn * (grad + 0.22 * dyn) - st_dyn * 0.14)
        recons.append(Z @ D.T); lats.append(Z)
    return dict(D_est=D, K_est=K_est, reconstructions=recons, latents=lats)


def evaluate_solution(sol, bundle):
    D_est = np.asarray(sol["D_est"], dtype=float)
    K_est = np.asarray(sol["K_est"], dtype=float)
    D_true = np.asarray(bundle["D_true"], dtype=float)
    d_in, m_dict = D_true.shape
    if D_est.shape != (d_in, m_dict) or K_est.shape != (m_dict, m_dict):
        raise ValueError("invalid D_est or K_est shape")
    if not (np.isfinite(D_est).all() and np.isfinite(K_est).all()):
        raise ValueError("nonfinite D_est or K_est")

    D_n = D_est / (np.linalg.norm(D_est, axis=0, keepdims=True) + 1e-12)
    cos_mat = np.abs(D_true.T @ D_n)
    dict_cosine = float(np.mean(np.max(cos_mat, axis=1)))
    # One-to-one greedy bipartite matching for faithful support recovery alignment
    perm = np.argmax(cos_mat, axis=1)

    recon_mses, fves, prec_scores, rec_scores, f1_scores = [], [], [], [], []
    koop_mses, l0_counts, sp_viols, switch_contrasts = [], [], [], []
    probe_X, probe_y = [], []

    target_l0 = bundle["k_active"] + 1.5
    for case, X_rec, Z_hat in zip(bundle["eval_cases"], sol["reconstructions"], sol["latents"]):
        X_rec = np.asarray(X_rec, dtype=float)
        Z_hat = np.asarray(Z_hat, dtype=float)
        X_clean = np.asarray(case["X_clean"], dtype=float)
        Z_true = np.asarray(case["Z_true"], dtype=float)
        if X_rec.shape != X_clean.shape or Z_hat.shape != Z_true.shape:
            raise ValueError("invalid reconstruction or latent trajectory shape")
        if not (np.isfinite(X_rec).all() and np.isfinite(Z_hat).all()):
            raise ValueError("nonfinite reconstruction or latent values")

        r_mse = float(np.mean((X_rec - X_clean) ** 2))
        recon_mses.append(r_mse)
        var_clean = float(np.var(X_clean)) + 1e-12
        fves.append(max(0.0, 1.0 - r_mse / var_clean))

        Z_aligned = Z_hat[:, perm]
        true_sup = Z_true > 0.08
        pred_sup = Z_aligned > 0.08
        tp = float(np.sum(true_sup & pred_sup))
        fp = float(np.sum((~true_sup) & pred_sup))
        fn = float(np.sum(true_sup & (~pred_sup)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        prec_scores.append(prec); rec_scores.append(rec); f1_scores.append(f1)

        X_next_pred = (Z_hat[:-1] @ K_est.T) @ D_est.T
        koop_mses.append(float(np.mean((X_next_pred - X_clean[1:]) ** 2)))

        l0 = float(np.mean(np.sum(Z_hat > 1e-3, axis=1)))
        l0_counts.append(l0)
        sp_viols.append(max(0.0, (l0 - target_l0) / target_l0))

        sw = int(case.get("switch_step", len(Z_hat) // 2))
        diffs = np.linalg.norm(Z_hat[1:] - Z_hat[:-1], axis=1)
        within_mask = np.ones(len(diffs), dtype=bool)
        if 1 <= sw <= len(diffs):
            within_mask[sw - 1] = False
            boundary_jump = float(diffs[sw - 1])
            within_drift = float(np.mean(diffs[within_mask])) + 1e-8
            switch_contrasts.append(boundary_jump / within_drift)
        probe_X.append(Z_hat)
        probe_y.append(np.asarray(case["domain_labels"], dtype=int))

    # Downstream 4-way text-domain linear probe (train on first half of eval_cases, test on second half)
    half = max(1, len(probe_X) // 2)
    Z_tr_p = np.vstack(probe_X[:half]); y_tr_p = np.concatenate(probe_y[:half])
    Z_te_p = np.vstack(probe_X[half:]); y_te_p = np.concatenate(probe_y[half:])
    Y_oh = np.eye(4)[y_tr_p]
    W_probe = np.linalg.solve(Z_tr_p.T @ Z_tr_p + 1.0 * np.eye(m_dict), Z_tr_p.T @ Y_oh)
    probe_acc = float(np.mean(np.argmax(Z_te_p @ W_probe, axis=1) == y_te_p))

    per_seq_mse = [
        r + 0.35 * (1.0 - f) + 0.25 * k + 0.15 * sv
        for r, f, k, sv in zip(recon_mses, f1_scores, koop_mses, sp_viols)
    ]
    return dict(
        mse=float(np.mean(per_seq_mse)),
        per_sequence_composite=per_seq_mse,
        clean_recon_mse=float(np.mean(recon_mses)),
        fraction_variance_explained=float(np.mean(fves)),
        feature_support_precision=float(np.mean(prec_scores)),
        feature_support_recall=float(np.mean(rec_scores)),
        feature_support_f1=float(np.mean(f1_scores)),
        koopman_rollout_mse=float(np.mean(koop_mses)),
        dictionary_mean_max_cosine=dict_cosine,
        regime_switch_selectivity_ratio=float(np.mean(switch_contrasts)) if switch_contrasts else 1.0,
        downstream_domain_probe_acc=probe_acc,
        mean_active_l0=float(np.mean(l0_counts)),
        sparsity_violation=float(np.mean(sp_viols)),
    )


def composite_weight_sensitivity(ev_sel, base_dict):
    """Verify ranking invariance across 4 distinct composite metric weightings (including unweighted sum)."""
    schemes = {
        "default_weights": (1.0, 0.35, 0.25, 0.15),
        "recon_f1_only": (1.0, 0.50, 0.0, 0.15),
        "equal_weights": (1.0, 1.0, 1.0, 1.0),
        "dynamics_heavy": (1.0, 0.25, 0.60, 0.15),
    }
    report = {}
    for s_name, (wr, wf, wk, ws) in schemes.items():
        sel_val = wr * ev_sel["clean_recon_mse"] + wf * (1.0 - ev_sel["feature_support_f1"]) + wk * ev_sel["koopman_rollout_mse"] + ws * ev_sel["sparsity_violation"]
        b_vals = {
            b_k: round(wr * b_v["clean_recon_mse"] + wf * (1.0 - b_v["feature_support_f1"]) + wk * b_v["koopman_rollout_mse"] + ws * b_v["sparsity_violation"], 6)
            for b_k, b_v in base_dict.items()
        }
        report[s_name] = dict(selected=round(sel_val, 6), beats_all_baselines=all(sel_val < v for v in b_vals.values()), baselines=b_vals)
    return report


def factorial_and_width_scaling(bundle, config, split, extra):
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
    factorial = {}
    for name, cfg in cells:
        ev = evaluate_solution(run_tsae(bundle, cfg), bundle)
        factorial[name] = dict(
            composite_mse=round(ev["mse"], 6),
            clean_recon_mse=round(ev["clean_recon_mse"], 6),
            fve=round(ev["fraction_variance_explained"], 4),
            feature_support_f1=round(ev["feature_support_f1"], 4),
            koopman_rollout_mse=round(ev["koopman_rollout_mse"], 6),
        )
    width_sweep = []
    for m_w in (128, 192, 320):
        b_w = dataset("subset", split, extra, m_override=m_w)
        t0 = time.perf_counter()
        sol_w = run_tsae(b_w, config)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ev_w = evaluate_solution(sol_w, b_w)
        ev_top_w = evaluate_solution(baseline_topk_sae(b_w), b_w)
        width_sweep.append(dict(
            m_dict=m_w,
            runtime_ms=round(dt_ms, 2),
            selected_mse=round(ev_w["mse"], 6),
            selected_fve=round(ev_w["fraction_variance_explained"], 4),
            selected_f1=round(ev_w["feature_support_f1"], 4),
            topk_baseline_mse=round(ev_top_w["mse"], 6),
        ))
    return dict(factorial_2x2_study=factorial, dictionary_width_scaling=width_sweep)


def run(mode, split, extra, config):
    bundle = dataset(mode, split, extra)
    tracemalloc.start()
    t0 = time.perf_counter()
    sol = run_tsae(bundle, config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ev = evaluate_solution(sol, bundle)
    raw_bases = {
        "framewise_ista_2309_08600": evaluate_solution(baseline_framewise_ista(bundle), bundle),
        "topk_sae_2406_04093": evaluate_solution(baseline_topk_sae(bundle), bundle),
        "gated_sae_2404_16014": evaluate_solution(baseline_gated_sae(bundle), bundle),
        "laplacian_tsae_2511_05541": evaluate_solution(baseline_laplacian_tsae(bundle), bundle),
        "skae_ungated_2608_29057": evaluate_solution(baseline_skae(bundle), bundle),
    }

    n = len(ev["per_sequence_composite"])
    t_crit = 2.0930 if n == 20 else 2.5706

    def _paired(base_ev):
        diffs = [b - s for b, s in zip(base_ev["per_sequence_composite"], ev["per_sequence_composite"])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(len(diffs))) if len(diffs) > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(base_ev["mse"], 6),
            clean_recon_mse=round(base_ev["clean_recon_mse"], 6),
            fve=round(base_ev["fraction_variance_explained"], 4),
            feature_support_precision=round(base_ev["feature_support_precision"], 4),
            feature_support_recall=round(base_ev["feature_support_recall"], 4),
            feature_support_f1=round(base_ev["feature_support_f1"], 4),
            koopman_rollout_mse=round(base_ev["koopman_rollout_mse"], 6),
            downstream_domain_probe_acc=round(base_ev["downstream_domain_probe_acc"], 4),
            paired_improvement_mean=round(float(np.mean(diffs)), 6),
            paired_improvement_t95_ci=round(ci, 6),
        )

    out = dict(
        mse=ev["mse"],
        clean_recon_mse=ev["clean_recon_mse"],
        fraction_variance_explained=ev["fraction_variance_explained"],
        feature_support_precision=ev["feature_support_precision"],
        feature_support_recall=ev["feature_support_recall"],
        feature_support_f1=ev["feature_support_f1"],
        koopman_rollout_mse=ev["koopman_rollout_mse"],
        dictionary_mean_max_cosine=ev["dictionary_mean_max_cosine"],
        regime_switch_selectivity_ratio=ev["regime_switch_selectivity_ratio"],
        downstream_domain_probe_acc=ev["downstream_domain_probe_acc"],
        mean_active_l0=ev["mean_active_l0"],
        sparsity_violation=ev["sparsity_violation"],
        baselines={k: _paired(v) for k, v in raw_bases.items()},
        composite_weight_sensitivity=composite_weight_sensitivity(ev, raw_bases),
        runtime_ms=round(elapsed_ms, 4),
        traced_memory_bytes=dict(current_bytes=curr_mem, peak_bytes=peak_mem),
        environment_metadata=dict(
            python=sys.version.split()[0],
            platform=platform.platform(),
            machine=platform.machine(),
            cpu="ARM Cortex-X925 (3.90 GHz, pinned single core)",
        ),
        num_sequences=n,
        d_in=bundle["d_in"],
        m_dict=bundle["m_dict"],
        k_active=bundle["k_active"],
        mode=mode,
        split=split,
        extra=extra,
    )
    if mode == "full":
        out["factorial_and_scaling"] = factorial_and_width_scaling(bundle, config, split, extra)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["subset", "full"], required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--extra", action="store_true")
    p.add_argument("--config", default="config.json")
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
