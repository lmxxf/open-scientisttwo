import argparse
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
from data import dataset
from model import run_tsae


def _clone_public_bundle(bundle):
    return {
        "d_in": int(bundle["d_in"]),
        "m_dict": int(bundle["m_dict"]),
        "D_init": np.asarray(bundle["D_init"], dtype=float).copy(),
        "train_sequences": [np.asarray(x, dtype=float).copy() for x in bundle["train_sequences"]],
        "eval_sequences": [np.asarray(x, dtype=float).copy() for x in bundle["eval_sequences"]],
    }


def _lip_step(D, extra_curv=0.0):
    return 0.92 / (float(np.linalg.norm(D, ord=2) ** 2) + extra_curv + 1e-6)


def _refine_dict(D_init, train_seqs, lam=0.15, steps=4):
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


def baseline_relu_ista(bundle):
    D = _refine_dict(bundle["D_init"], bundle["train_sequences"])
    st = _lip_step(D)
    recons, lats = [], []
    for X in bundle["eval_sequences"]:
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(20):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D) - st * 0.16)
        recons.append(Z @ D.T)
        lats.append(Z)
    return dict(D_est=D, reconstructions=recons, latents=lats)


def baseline_topk_sae(bundle, k=8):
    D = _refine_dict(bundle["D_init"], bundle["train_sequences"])
    st = _lip_step(D)
    recons, lats = [], []
    for X in bundle["eval_sequences"]:
        Z = np.maximum(0.0, X @ D) * 0.25
        for _ in range(20):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D))
            out = np.zeros_like(Z)
            idx = np.argpartition(Z, -k, axis=1)[:, -k:]
            rows = np.arange(len(Z))[:, None]
            out[rows, idx] = Z[rows, idx]
            Z = out
        recons.append(Z @ D.T)
        lats.append(Z)
    return dict(D_est=D, reconstructions=recons, latents=lats)


def baseline_gated_sae(bundle, k=8):
    D = _refine_dict(bundle["D_init"], bundle["train_sequences"])
    st = _lip_step(D)
    recons, lats = [], []
    for X in bundle["eval_sequences"]:
        pre = X @ D
        gate_idx = np.argpartition(pre, -k, axis=1)[:, -k:]
        mask = np.zeros_like(pre)
        mask[np.arange(len(X))[:, None], gate_idx] = 1.0
        Z = np.maximum(0.0, pre) * mask * 0.25
        for _ in range(18):
            Z = np.maximum(0.0, Z - st * ((Z @ D.T - X) @ D)) * mask
        recons.append(Z @ D.T)
        lats.append(Z)
    return dict(D_est=D, reconstructions=recons, latents=lats)


def baseline_laplacian_tsae(bundle, lam=0.12, gamma=0.12, iters=24, dict_steps=4, dict_lr=0.30):
    def _norm_cols(M):
        return M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-12)

    def _encode(X, D, n_it):
        st = _lip_step(D, extra_curv=4.0 * max(0.0, gamma))
        Z = np.maximum(0.0, X @ D) * 0.25
        T = Z.shape[0]
        for _ in range(n_it):
            grad = (Z @ D.T - X) @ D
            if gamma > 0.0 and T > 1:
                lap = np.zeros_like(Z)
                if T > 2:
                    lap[1:-1] = 2.0 * Z[1:-1] - Z[:-2] - Z[2:]
                lap[0] = Z[0] - Z[1]
                lap[-1] = Z[-1] - Z[-2]
                grad = grad + gamma * lap
            Z = np.maximum(0.0, Z - st * grad - st * lam)
        return Z

    D = _norm_cols(np.asarray(bundle["D_init"], dtype=float).copy())
    for _ in range(dict_steps):
        G = np.zeros_like(D)
        H_diag = np.full(D.shape[1], 1e-2, dtype=float)
        for X in bundle["train_sequences"]:
            Z = _encode(X, D, max(6, iters // 2))
            G += (X - Z @ D.T).T @ Z
            H_diag += np.sum(Z ** 2, axis=0)
        D = _norm_cols(D + dict_lr * (G / H_diag[None, :]))

    recons, lats = [], []
    for X in bundle["eval_sequences"]:
        Z = _encode(X, D, iters)
        recons.append(Z @ D.T)
        lats.append(Z)
    return dict(D_est=D, reconstructions=recons, latents=lats)


def evaluate_solution(sol, public_bundle, private_oracle):
    D_est = np.asarray(sol["D_est"], dtype=float)
    D_true = np.asarray(private_oracle["D_true"], dtype=float)
    d_in, m_dict = D_true.shape
    if D_est.shape != (d_in, m_dict) or not np.isfinite(D_est).all():
        raise ValueError("invalid or nonfinite D_est")

    recons = sol["reconstructions"]
    lats = sol["latents"]
    oracles = private_oracle["eval_oracles"]
    if len(recons) != len(oracles) or len(lats) != len(oracles):
        raise ValueError("mismatched evaluation sequence count")

    D_n = D_est / (np.linalg.norm(D_est, axis=0, keepdims=True) + 1e-12)
    cos_mat = np.abs(D_true.T @ D_n)
    dict_cosine = float(np.mean(np.max(cos_mat, axis=1)))
    perm = np.argmax(cos_mat, axis=1)

    recon_mses, norm_mses, fves = [], [], []
    prec_scores, rec_scores, f1_scores = [], [], []
    l0_counts = []
    probe_X, probe_y = [], []

    for orc, X_rec, Z_hat in zip(oracles, recons, lats):
        X_rec = np.asarray(X_rec, dtype=float)
        Z_hat = np.asarray(Z_hat, dtype=float)
        X_clean = np.asarray(orc["X_clean"], dtype=float)
        Z_true = np.asarray(orc["Z_true"], dtype=float)
        if X_rec.shape != X_clean.shape or Z_hat.shape != Z_true.shape:
            raise ValueError("invalid reconstruction or latent shape")
        if not (np.isfinite(X_rec).all() and np.isfinite(Z_hat).all()):
            raise ValueError("nonfinite reconstruction or latent values")

        r_mse = float(np.mean((X_rec - X_clean) ** 2))
        var_clean = float(np.var(X_clean)) + 1e-12
        n_mse = r_mse / var_clean
        recon_mses.append(r_mse)
        norm_mses.append(n_mse)
        fves.append(max(0.0, 1.0 - n_mse))

        Z_aligned = Z_hat[:, perm]
        true_sup = Z_true > 0.08
        pred_sup = Z_aligned > 0.08
        tp = float(np.sum(true_sup & pred_sup))
        fp = float(np.sum((~true_sup) & pred_sup))
        fn = float(np.sum(true_sup & (~pred_sup)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        prec_scores.append(prec)
        rec_scores.append(rec)
        f1_scores.append(f1)

        l0_counts.append(float(np.mean(np.sum(Z_hat > 1e-3, axis=1))))
        probe_X.append(Z_hat)
        probe_y.append(np.asarray(orc["domain_labels"], dtype=int))

    half = max(1, len(probe_X) // 2)
    Z_tr_p = np.vstack(probe_X[:half])
    y_tr_p = np.concatenate(probe_y[:half])
    Z_te_p = np.vstack(probe_X[half:])
    y_te_p = np.concatenate(probe_y[half:])
    Y_oh = np.eye(4)[y_tr_p]
    W_probe = np.linalg.solve(Z_tr_p.T @ Z_tr_p + 1.0 * np.eye(m_dict), Z_tr_p.T @ Y_oh)
    probe_acc = float(np.mean(np.argmax(Z_te_p @ W_probe, axis=1) == y_te_p))

    normalized_clean_mse = float(np.mean(norm_mses))
    f1_mean = float(np.mean(f1_scores))
    score = 0.45 * normalized_clean_mse + 0.35 * (1.0 - f1_mean) + 0.20 * (1.0 - probe_acc)

    per_seq_loss = [
        0.45 * nm + 0.35 * (1.0 - f_i) + 0.20 * (1.0 - probe_acc)
        for nm, f_i in zip(norm_mses, f1_scores)
    ]
    return dict(
        mse=float(score),
        per_sequence_loss=per_seq_loss,
        clean_recon_mse=float(np.mean(recon_mses)),
        normalized_clean_mse=normalized_clean_mse,
        fve=float(np.mean(fves)),
        precision=float(np.mean(prec_scores)),
        recall=float(np.mean(rec_scores)),
        f1=f1_mean,
        probe_accuracy=probe_acc,
        dictionary_mean_max_cosine=dict_cosine,
        mean_active_l0=float(np.mean(l0_counts)),
    )


def _baseline_summary(base_ev, sel_ev):
    diffs = [b - s for b, s in zip(base_ev["per_sequence_loss"], sel_ev["per_sequence_loss"])]
    n = len(diffs)
    t_crit = 2.0930 if n == 20 else 2.5706
    ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n)) if n > 1 and statistics.stdev(diffs) > 0 else 0.0
    return dict(
        mse=round(base_ev["mse"], 6),
        clean_recon_mse=round(base_ev["clean_recon_mse"], 6),
        normalized_clean_mse=round(base_ev["normalized_clean_mse"], 6),
        fve=round(base_ev["fve"], 4),
        precision=round(base_ev["precision"], 4),
        recall=round(base_ev["recall"], 4),
        f1=round(base_ev["f1"], 4),
        probe_accuracy=round(base_ev["probe_accuracy"], 4),
        paired_delta_mean=round(float(np.mean(diffs)), 6),
        paired_delta_t95_ci=round(ci, 6),
    )


def run(mode, split, extra, config):
    public_bundle, private_oracle = dataset(mode, split, extra)
    t0 = time.perf_counter()
    sol = run_tsae(_clone_public_bundle(public_bundle), config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ev = evaluate_solution(sol, public_bundle, private_oracle)
    raw_bases = {
        "relu_ista": evaluate_solution(baseline_relu_ista(_clone_public_bundle(public_bundle)), public_bundle, private_oracle),
        "topk_sae": evaluate_solution(baseline_topk_sae(_clone_public_bundle(public_bundle)), public_bundle, private_oracle),
        "gated_sae": evaluate_solution(baseline_gated_sae(_clone_public_bundle(public_bundle)), public_bundle, private_oracle),
        "laplacian_tsae": evaluate_solution(baseline_laplacian_tsae(public_bundle), public_bundle, private_oracle),
    }

    return dict(
        mse=ev["mse"],
        clean_recon_mse=ev["clean_recon_mse"],
        normalized_clean_mse=ev["normalized_clean_mse"],
        fve=ev["fve"],
        precision=ev["precision"],
        recall=ev["recall"],
        f1=ev["f1"],
        probe_accuracy=ev["probe_accuracy"],
        dictionary_mean_max_cosine=ev["dictionary_mean_max_cosine"],
        mean_active_l0=ev["mean_active_l0"],
        baselines={k: _baseline_summary(v, ev) for k, v in raw_bases.items()},
        runtime_ms=round(elapsed_ms, 4),
        num_sequences=len(public_bundle["eval_sequences"]),
        d_in=public_bundle["d_in"],
        m_dict=public_bundle["m_dict"],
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
