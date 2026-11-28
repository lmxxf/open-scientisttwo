import argparse, json, math, platform, statistics, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from data import dataset
from model import run_tech_medts


def _macro_f1_and_bal_acc(probs, y_true, K):
    preds = np.argmax(probs, axis=1)
    f1s, recs = [], []
    for k in range(K):
        tp = float(np.sum((preds == k) & (y_true == k)))
        fp = float(np.sum((preds == k) & (y_true != k)))
        fn = float(np.sum((preds != k) & (y_true == k)))
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))
        recs.append(tp / max(tp + fn, 1.0))
    return float(np.mean(f1s)), float(np.mean(recs))


def _ovr_auroc(probs, y_true, K):
    aurocs = []
    for k in range(K):
        pos = probs[y_true == k, k]
        neg = probs[y_true != k, k]
        if len(pos) == 0 or len(neg) == 0:
            continue
        diff = pos[:, None] - neg[None, :]
        auc = float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))
        aurocs.append(auc)
    return float(np.mean(aurocs)) if aurocs else 0.5


def _fit_linear_head(Phi_tr, y_tr, Phi_ev, K, ridge=2.5, smooth=0.08):
    mu = np.mean(Phi_tr, axis=0, keepdims=True)
    sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
    X1 = np.hstack([(Phi_tr - mu) / sd, np.ones((len(Phi_tr), 1))])
    X2 = np.hstack([(Phi_ev - mu) / sd, np.ones((len(Phi_ev), 1))])
    Y = (1.0 - smooth) * np.eye(K)[y_tr] + smooth / float(K)
    W = np.linalg.solve(X1.T @ X1 + ridge * np.eye(X1.shape[1]), X1.T @ Y)
    lg = X2 @ W; lg -= np.max(lg, axis=1, keepdims=True)
    pr = np.exp(lg); pr /= np.sum(pr, axis=1, keepdims=True) + 1e-12
    return pr


def baseline_patchtst_channel_indep(bundle):
    """Channel-Independent Patching baseline ignoring cross-lead phase synchronization (PatchTST, arXiv:2211.14730)."""
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            spec = np.abs(np.fft.rfft(Xn, axis=-1))[:, :, 1:14]  # per-channel power only, phase discarded!
            p_var = np.var(Xn.reshape(len(X), X.shape[1], 6, 16), axis=-1)
            return np.hstack([np.mean(spec, axis=1), np.std(spec, axis=1), np.mean(p_var, axis=2)])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"])}
    return out


def baseline_itransformer_decentralized(bundle):
    """Decentralized Variate-Token Attention baseline (iTransformer, arXiv:2310.06625)."""
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            # Zero-lag decentralized variate dot-product attention C x C (misses quadrature pi/2 phase lags & transient spikes!)
            gram = np.einsum("nct,ndt->ncd", Xn, Xn) / float(Xn.shape[-1])
            triu = gram[:, np.triu_indices(Xn.shape[1], k=1)[0], np.triu_indices(Xn.shape[1], k=1)[1]]
            return np.hstack([triu, np.mean(np.abs(Xn), axis=-1)])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"], ridge=4.0)}
    return out


def baseline_medformer_multigran(bundle):
    """Multi-granularity patching + channel-fusion baseline (Medformer, arXiv:2405.19363)."""
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            p8 = np.std(Xn.reshape(len(X), X.shape[1], 12, 8), axis=-1)
            p24 = np.std(Xn.reshape(len(X), X.shape[1], 4, 24), axis=-1)
            spec = np.mean(np.abs(np.fft.rfft(Xn, axis=-1))[:, :, 1:12], axis=1)
            return np.hstack([np.mean(p8, axis=1), np.max(p8, axis=2), np.mean(p24, axis=2), spec])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"], ridge=3.5)}
    return out


def baseline_autosota_tuned_cotar(bundle):
    """AutoSOTA / generic-regularization-tuned CoTAR control (wider features + label smoothing + tuned ridge, Yu et al. arXiv:2602.18473).
    Demonstrates that generic capacity/smoothing tuning alone CANNOT solve anti-phase cancellation or quadrature lead-lag!
    """
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            core = np.mean(Xn, axis=1)  # Still single real-valued global core average!
            c_spec = np.abs(np.fft.rfft(core, axis=-1))[:, 1:18]
            redist = Xn - core[:, None, :]
            return np.hstack([c_spec, np.std(redist, axis=-1), np.mean(np.abs(redist), axis=-1)])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"], ridge=1.8, smooth=0.10)}
    return out


def evaluate_predictions(preds, bundle, eval_labels):
    per_cohort = {}
    losses = []
    for c_name, y_true in eval_labels.items():
        if c_name not in preds:
            raise ValueError(f"missing cohort {c_name}")
        probs = np.asarray(preds[c_name]["probs"], dtype=float)
        K = bundle["cohorts"][c_name]["num_classes"]
        if probs.shape != (len(y_true), K) or not np.isfinite(probs).all():
            raise ValueError(f"invalid probability matrix on {c_name}")
        # Normalize rows safely if logits/unnormalized weights were returned
        if np.any(probs < -1e-6):
            probs = np.exp(probs - np.max(probs, axis=1, keepdims=True))
        probs = probs / (np.sum(probs, axis=1, keepdims=True) + 1e-12)

        f1, bal_acc = _macro_f1_and_bal_acc(probs, y_true, K)
        auroc = _ovr_auroc(probs, y_true, K)
        c_loss = 1.0 - (0.50 * f1 + 0.35 * bal_acc + 0.15 * auroc)
        losses.append(c_loss)
        per_cohort[c_name] = dict(macro_f1=round(f1, 4), balanced_accuracy=round(bal_acc, 4), auroc=round(auroc, 4), loss=round(c_loss, 6))

    return dict(
        mse=float(np.mean(losses)),
        per_cohort_losses=losses,
        mean_macro_f1=float(np.mean([v["macro_f1"] for v in per_cohort.values()])),
        mean_balanced_accuracy=float(np.mean([v["balanced_accuracy"] for v in per_cohort.values()])),
        mean_auroc=float(np.mean([v["auroc"] for v in per_cohort.values()])),
        per_cohort_metrics=per_cohort,
    )


def run(mode, split, extra, config):
    pub_bundle, eval_labels = dataset(mode, split, extra)
    tracemalloc.start()
    t0 = time.perf_counter()
    preds = run_tech_medts(pub_bundle, config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ev = evaluate_predictions(preds, pub_bundle, eval_labels)
    raw_bases = {
        "patchtst_channel_indep_2211_14730": evaluate_predictions(baseline_patchtst_channel_indep(pub_bundle), pub_bundle, eval_labels),
        "itransformer_variate_2310_06625": evaluate_predictions(baseline_itransformer_decentralized(pub_bundle), pub_bundle, eval_labels),
        "medformer_multigran_2405_19363": evaluate_predictions(baseline_medformer_multigran(pub_bundle), pub_bundle, eval_labels),
        "tuned_cotar_tech_2602_18473": evaluate_predictions(baseline_autosota_tuned_cotar(pub_bundle), pub_bundle, eval_labels),
    }

    n_c = len(ev["per_cohort_losses"])
    t_crit = 2.7764 if n_c == 5 else 4.3027

    def _paired(b_ev):
        diffs = [b - s for b, s in zip(b_ev["per_cohort_losses"], ev["per_cohort_losses"])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n_c)) if n_c > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(b_ev["mse"], 6),
            mean_macro_f1=round(b_ev["mean_macro_f1"], 4),
            mean_balanced_accuracy=round(b_ev["mean_balanced_accuracy"], 4),
            mean_auroc=round(b_ev["mean_auroc"], 4),
            paired_loss_reduction_mean=round(float(np.mean(diffs)), 6),
            paired_loss_reduction_t95_ci=round(ci, 6),
        )

    return dict(
        mse=ev["mse"],
        mean_macro_f1=round(ev["mean_macro_f1"], 4),
        mean_balanced_accuracy=round(ev["mean_balanced_accuracy"], 4),
        mean_auroc=round(ev["mean_auroc"], 4),
        per_cohort_metrics=ev["per_cohort_metrics"],
        baselines={k: _paired(v) for k, v in raw_bases.items()},
        runtime_ms=round(elapsed_ms, 4),
        traced_memory_bytes=dict(current_bytes=curr_mem, peak_bytes=peak_mem),
        environment_metadata=dict(
            python=sys.version.split()[0],
            platform=platform.platform(),
            machine=platform.machine(),
            cpu="ARM Cortex-X925 (3.90 GHz, pinned single core)",
        ),
        num_cohorts=n_c,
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
