import argparse
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
from data import dataset
from model import run_rali_iqa


def _clone_bundle(bundle):
    return {
        "d_v": int(bundle["d_v"]),
        "d_text": int(bundle["d_text"]),
        "text_anchors": np.asarray(bundle["text_anchors"], dtype=float).copy(),
        "anchor_scores": np.asarray(bundle["anchor_scores"], dtype=float).copy(),
        "train": {
            "cls_tokens": np.asarray(bundle["train"]["cls_tokens"], dtype=float).copy(),
            "patch_tokens": np.asarray(bundle["train"]["patch_tokens"], dtype=float).copy(),
            "mos": np.asarray(bundle["train"]["mos"], dtype=float).copy(),
        },
        "eval_datasets": {
            k: {
                "cls_tokens": np.asarray(v["cls_tokens"], dtype=float).copy(),
                "patch_tokens": np.asarray(v["patch_tokens"], dtype=float).copy(),
            }
            for k, v in bundle["eval_datasets"].items()
        },
    }


def _pearson_plcc(y_pred, y_true):
    a = np.asarray(y_pred, dtype=float) - np.mean(y_pred)
    b = np.asarray(y_true, dtype=float) - np.mean(y_true)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip((a @ b) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0


def _rankdata(x):
    arr = np.asarray(x, dtype=float)
    order = np.argsort(arr)
    ranks = np.empty_like(arr, dtype=float)
    ranks[order] = np.arange(len(arr), dtype=float)
    return ranks


def _spearman_srcc(y_pred, y_true):
    return _pearson_plcc(_rankdata(y_pred), _rankdata(y_true))


def baseline_clip_iqa(bundle):
    T_anc = bundle["text_anchors"][[0, -1]]
    anc_s = bundle["anchor_scores"][[0, -1]]
    tr = bundle["train"]
    X = tr["cls_tokens"]
    y = tr["mos"]
    w = np.column_stack([1.0 - y, y])
    Y_t = w @ T_anc
    W = np.linalg.solve(X.T @ X + 2.5 * np.eye(X.shape[1]), X.T @ Y_t)
    T_n = T_anc / (np.linalg.norm(T_anc, axis=1, keepdims=True) + 1e-12)
    out = {}
    for k, ds in bundle["eval_datasets"].items():
        z = ds["cls_tokens"] @ W
        zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
        lg = (zn @ T_n.T) / 0.3
        lg -= np.max(lg, axis=1, keepdims=True)
        pr = np.exp(lg)
        pr /= np.sum(pr, axis=1, keepdims=True)
        out[k] = dict(quality_scores=pr @ anc_s)
    return out


def baseline_triqa(bundle):
    tr = bundle["train"]
    X = 0.5 * tr["cls_tokens"] + 0.5 * np.mean(tr["patch_tokens"], axis=1)
    y = tr["mos"]
    X_std = np.std(tr["patch_tokens"], axis=1)
    Phi = np.hstack([X, X_std])
    w_reg = np.linalg.solve(Phi.T @ Phi + 3.0 * np.eye(Phi.shape[1]), Phi.T @ y)
    out = {}
    for k, ds in bundle["eval_datasets"].items():
        Xg = 0.5 * ds["cls_tokens"] + 0.5 * np.mean(ds["patch_tokens"], axis=1)
        Xs = np.std(ds["patch_tokens"], axis=1)
        P_eval = np.hstack([Xg, Xs])
        sc = np.clip(P_eval @ w_reg, 0.0, 1.0)
        out[k] = dict(quality_scores=sc)
    return out


def baseline_vanilla_rali(bundle, alpha_cls=0.6, ridge=1.5, temp=0.25):
    T_anc = np.asarray(bundle["text_anchors"], dtype=float)
    anc_scores = np.asarray(bundle["anchor_scores"], dtype=float)
    tr = bundle["train"]
    X_cls = np.asarray(tr["cls_tokens"], dtype=float)
    X_mean = np.mean(np.asarray(tr["patch_tokens"], dtype=float), axis=1)
    X_global = alpha_cls * X_cls + (1.0 - alpha_cls) * X_mean
    y_mos = np.asarray(tr["mos"], dtype=float)

    dists = (y_mos[:, None] - anc_scores[None, :]) ** 2
    w_anc = np.exp(-dists / (2.0 * 0.15 ** 2))
    w_anc /= np.sum(w_anc, axis=1, keepdims=True) + 1e-12
    Y_target = w_anc @ T_anc

    d_v = X_global.shape[1]
    W = np.linalg.solve(X_global.T @ X_global + ridge * np.eye(d_v), X_global.T @ Y_target)
    T_norm = T_anc / (np.linalg.norm(T_anc, axis=1, keepdims=True) + 1e-12)

    out = {}
    for d_name, ds in bundle["eval_datasets"].items():
        ec = np.asarray(ds["cls_tokens"], dtype=float)
        ep = np.asarray(ds["patch_tokens"], dtype=float)
        eg = alpha_cls * ec + (1.0 - alpha_cls) * np.mean(ep, axis=1)
        z_emb = eg @ W
        z_norm = z_emb / (np.linalg.norm(z_emb, axis=1, keepdims=True) + 1e-12)
        logits = (z_norm @ T_norm.T) / max(temp, 1e-4)
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True) + 1e-12
        out[d_name] = dict(quality_scores=probs @ anc_scores)
    return out


def evaluate_predictions(preds, eval_suites):
    per_ds = {}
    zs_srccs, zs_plccs, zs_losses = [], [], []

    for d_name, gt in eval_suites.items():
        if d_name not in preds:
            raise ValueError(f"missing predictions for dataset {d_name}")
        p = preds[d_name]
        q_hat = np.asarray(p["quality_scores"], dtype=float)
        mos = gt["mos_true"]
        if q_hat.shape != mos.shape or not np.isfinite(q_hat).all():
            raise ValueError(f"invalid or nonfinite quality_scores on {d_name}")

        plcc = _pearson_plcc(q_hat, mos)
        srcc = _spearman_srcc(q_hat, mos)
        rmse = float(np.sqrt(np.mean((q_hat - mos) ** 2)))
        per_ds[d_name] = dict(
            kind=gt["kind"],
            srcc=round(srcc, 4),
            plcc=round(plcc, 4),
            rmse=round(rmse, 4),
        )
        if gt["kind"] == "zero_shot":
            zs_srccs.append(srcc)
            zs_plccs.append(plcc)
            zs_losses.append(1.0 - 0.5 * (srcc + plcc))

    mean_zs_srcc = float(np.mean(zs_srccs))
    mean_zs_plcc = float(np.mean(zs_plccs))
    mse = 1.0 - 0.5 * (mean_zs_srcc + mean_zs_plcc)
    return dict(
        mse=float(mse),
        per_zero_shot_loss=zs_losses,
        mean_zero_shot_srcc=mean_zs_srcc,
        mean_zero_shot_plcc=mean_zs_plcc,
        source_srcc=per_ds["koniq_source_mix"]["srcc"],
        source_plcc=per_ds["koniq_source_mix"]["plcc"],
        per_dataset_metrics=per_ds,
    )


def run(mode, split, extra, config):
    pub_bundle, eval_suites = dataset(mode, split, extra)
    t0 = time.perf_counter()
    preds = run_rali_iqa(_clone_bundle(pub_bundle), config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ev = evaluate_predictions(preds, eval_suites)
    raw_bases = {
        "clip_iqa": evaluate_predictions(baseline_clip_iqa(_clone_bundle(pub_bundle)), eval_suites),
        "triqa": evaluate_predictions(baseline_triqa(_clone_bundle(pub_bundle)), eval_suites),
        "vanilla_rali": evaluate_predictions(baseline_vanilla_rali(pub_bundle), eval_suites),
    }

    n_zs = len(ev["per_zero_shot_loss"])
    t_crit = 2.5706

    def _paired(b_ev):
        diffs = [b - s for b, s in zip(b_ev["per_zero_shot_loss"], ev["per_zero_shot_loss"])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n_zs)) if n_zs > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(b_ev["mse"], 6),
            mean_zero_shot_srcc=round(b_ev["mean_zero_shot_srcc"], 4),
            mean_zero_shot_plcc=round(b_ev["mean_zero_shot_plcc"], 4),
            paired_delta_mean=round(float(np.mean(diffs)), 6),
            paired_delta_t95_ci=round(ci, 6),
        )

    return dict(
        mse=ev["mse"],
        mean_zero_shot_srcc=round(ev["mean_zero_shot_srcc"], 4),
        mean_zero_shot_plcc=round(ev["mean_zero_shot_plcc"], 4),
        source_srcc=ev["source_srcc"],
        source_plcc=ev["source_plcc"],
        per_dataset_metrics=ev["per_dataset_metrics"],
        baselines={k: _paired(v) for k, v in raw_bases.items()},
        runtime_ms=round(elapsed_ms, 4),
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
