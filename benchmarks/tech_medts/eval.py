import argparse
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
from data import dataset
from model import run_tech_medts


def _clone_bundle(bundle):
    return {
        "cohorts": {
            k: {
                "num_classes": int(v["num_classes"]),
                "X_train": np.asarray(v["X_train"], dtype=float).copy(),
                "y_train": np.asarray(v["y_train"], dtype=int).copy(),
                "X_eval": np.asarray(v["X_eval"], dtype=float).copy(),
            }
            for k, v in bundle["cohorts"].items()
        }
    }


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


def _fit_linear_head(Phi_tr, y_tr, Phi_ev, K, ridge=2.5, smooth=0.05):
    mu = np.mean(Phi_tr, axis=0, keepdims=True)
    sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
    X1 = np.hstack([(Phi_tr - mu) / sd, np.ones((len(Phi_tr), 1))])
    X2 = np.hstack([(Phi_ev - mu) / sd, np.ones((len(Phi_ev), 1))])
    Y = (1.0 - smooth) * np.eye(K)[y_tr] + smooth / float(K)
    W = np.linalg.solve(X1.T @ X1 + ridge * np.eye(X1.shape[1]), X1.T @ Y)
    lg = X2 @ W
    lg -= np.max(lg, axis=1, keepdims=True)
    pr = np.exp(lg)
    pr /= np.sum(pr, axis=1, keepdims=True) + 1e-12
    return pr


def baseline_patchtst(bundle):
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            spec = np.abs(np.fft.rfft(Xn, axis=-1))[:, :, 1:14]
            p_var = np.var(Xn.reshape(len(X), X.shape[1], 6, 16), axis=-1)
            return np.hstack([np.mean(spec, axis=1), np.std(spec, axis=1), np.mean(p_var, axis=2)])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"])}
    return out


def baseline_itransformer(bundle):
    out = {}
    for c_name, ch in bundle["cohorts"].items():
        def feat(X):
            Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
            gram = np.einsum("nct,ndt->ncd", Xn, Xn) / float(Xn.shape[-1])
            triu = gram[:, np.triu_indices(Xn.shape[1], k=1)[0], np.triu_indices(Xn.shape[1], k=1)[1]]
            return np.hstack([triu, np.mean(np.abs(Xn), axis=-1)])
        out[c_name] = {"probs": _fit_linear_head(feat(ch["X_train"]), ch["y_train"], feat(ch["X_eval"]), ch["num_classes"], ridge=4.0)}
    return out


def baseline_medformer(bundle):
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


def baseline_cotar_tech(bundle, ridge=2.0, smooth=0.05, patch_len=16):
    def _feat_cotar(X):
        X = np.asarray(X, dtype=float)
        Xn = (X - np.mean(X, axis=-1, keepdims=True)) / (np.std(X, axis=-1, keepdims=True) + 1e-6)
        N, C, T = Xn.shape
        n_patches = max(1, T // patch_len)
        Xp = Xn[:, :, :n_patches * patch_len].reshape(N, C, n_patches, patch_len)
        core_patches = np.mean(Xp, axis=1)
        core_series = np.mean(Xn, axis=1)
        redist = Xp - core_patches[:, None, :, :]
        f_c_mean = np.mean(core_patches, axis=1)
        f_c_std = np.std(core_patches, axis=1)
        c_spec = np.abs(np.fft.rfft(core_series, axis=-1))[:, 1:min(17, T // 2 + 1)]
        ch_spec = np.mean(np.abs(np.fft.rfft(Xn, axis=-1))[:, :, 1:min(13, T // 2 + 1)], axis=1)
        f_r_energy = np.mean(redist ** 2, axis=(2, 3))
        f_r_pstd = np.std(np.sqrt(np.mean(redist ** 2, axis=-1) + 1e-8), axis=2)
        return np.hstack([f_c_mean, f_c_std, c_spec, ch_spec, f_r_energy, f_r_pstd])

    out = {}
    for c_name, ch in bundle["cohorts"].items():
        out[c_name] = {
            "probs": _fit_linear_head(
                _feat_cotar(ch["X_train"]),
                ch["y_train"],
                _feat_cotar(ch["X_eval"]),
                ch["num_classes"],
                ridge=ridge,
                smooth=smooth,
            )
        }
    return out


def evaluate_predictions(preds, bundle, eval_labels):
    per_cohort = {}
    losses = []
    f1_list, bal_list, auc_list = [], [], []
    for c_name, y_true in eval_labels.items():
        if c_name not in preds:
            raise ValueError(f"missing cohort {c_name}")
        probs = np.asarray(preds[c_name]["probs"], dtype=float)
        K = bundle["cohorts"][c_name]["num_classes"]
        if probs.shape != (len(y_true), K) or not np.isfinite(probs).all():
            raise ValueError(f"invalid probability matrix on {c_name}")
        if np.any(probs < -1e-6):
            probs = np.exp(probs - np.max(probs, axis=1, keepdims=True))
        probs = probs / (np.sum(probs, axis=1, keepdims=True) + 1e-12)

        f1, bal_acc = _macro_f1_and_bal_acc(probs, y_true, K)
        auroc = _ovr_auroc(probs, y_true, K)
        c_loss = 1.0 - (0.50 * f1 + 0.35 * bal_acc + 0.15 * auroc)
        losses.append(c_loss)
        f1_list.append(f1)
        bal_list.append(bal_acc)
        auc_list.append(auroc)
        per_cohort[c_name] = dict(
            macro_f1=round(f1, 4),
            balanced_accuracy=round(bal_acc, 4),
            auroc=round(auroc, 4),
            loss=round(c_loss, 6),
        )

    macro_f1 = float(np.mean(f1_list))
    balanced_accuracy = float(np.mean(bal_list))
    auroc = float(np.mean(auc_list))
    mse = 1.0 - (0.50 * macro_f1 + 0.35 * balanced_accuracy + 0.15 * auroc)
    return dict(
        mse=float(mse),
        per_cohort_losses=losses,
        macro_f1=macro_f1,
        balanced_accuracy=balanced_accuracy,
        auroc=auroc,
        per_cohort_metrics=per_cohort,
    )


def run(mode, split, extra, config):
    pub_bundle, eval_labels = dataset(mode, split, extra)
    t0 = time.perf_counter()
    preds = run_tech_medts(_clone_bundle(pub_bundle), config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ev = evaluate_predictions(preds, pub_bundle, eval_labels)
    raw_bases = {
        "patchtst": evaluate_predictions(baseline_patchtst(_clone_bundle(pub_bundle)), pub_bundle, eval_labels),
        "itransformer": evaluate_predictions(baseline_itransformer(_clone_bundle(pub_bundle)), pub_bundle, eval_labels),
        "medformer": evaluate_predictions(baseline_medformer(_clone_bundle(pub_bundle)), pub_bundle, eval_labels),
        "cotar_tech": evaluate_predictions(baseline_cotar_tech(pub_bundle), pub_bundle, eval_labels),
    }

    n_c = len(ev["per_cohort_losses"])
    t_crit = 2.7764 if n_c == 5 else 4.3027

    def _paired(b_ev):
        diffs = [b - s for b, s in zip(b_ev["per_cohort_losses"], ev["per_cohort_losses"])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n_c)) if n_c > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(b_ev["mse"], 6),
            macro_f1=round(b_ev["macro_f1"], 4),
            balanced_accuracy=round(b_ev["balanced_accuracy"], 4),
            auroc=round(b_ev["auroc"], 4),
            paired_delta_mean=round(float(np.mean(diffs)), 6),
            paired_delta_t95_ci=round(ci, 6),
        )

    return dict(
        mse=ev["mse"],
        macro_f1=round(ev["macro_f1"], 4),
        balanced_accuracy=round(ev["balanced_accuracy"], 4),
        auroc=round(ev["auroc"], 4),
        per_cohort_metrics=ev["per_cohort_metrics"],
        baselines={k: _paired(v) for k, v in raw_bases.items()},
        runtime_ms=round(elapsed_ms, 4),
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
