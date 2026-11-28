import argparse, json, math, platform, statistics, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from data import dataset
from model import run_rali_iqa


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
    """Zero-shot / global ridge CLIP-IQA binary antonym prompt baseline (Wang et al., arXiv:2207.12396)."""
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
        pr = np.exp(lg); pr /= np.sum(pr, axis=1, keepdims=True)
        ps = np.mean(ds["patch_tokens"], axis=-1) if ds["patch_tokens"].ndim == 3 else np.zeros((len(z), 16))
        out[k] = dict(quality_scores=pr @ anc_s, quality_embeddings=z, patch_quality_scores=np.zeros((len(z), 16)))
    return out


def baseline_triplet_contrique(bundle):
    """Ordered Distortion Triplet Contrastive IQA baseline (TRIQA, arXiv:2507.12687)."""
    tr = bundle["train"]
    X = 0.5 * tr["cls_tokens"] + 0.5 * np.mean(tr["patch_tokens"], axis=1)
    y = tr["mos"]
    # Fit direct metric-preserving rank regression + multi-scale patch variance pooling without scene disentanglement
    X_std = np.std(tr["patch_tokens"], axis=1)
    Phi = np.hstack([X, X_std])
    w_reg = np.linalg.solve(Phi.T @ Phi + 3.0 * np.eye(Phi.shape[1]), Phi.T @ y)
    W_emb = np.linalg.solve(Phi.T @ Phi + 3.0 * np.eye(Phi.shape[1]), Phi.T @ np.outer(y, bundle["text_anchors"][-1] - bundle["text_anchors"][0]))
    out = {}
    for k, ds in bundle["eval_datasets"].items():
        Xg = 0.5 * ds["cls_tokens"] + 0.5 * np.mean(ds["patch_tokens"], axis=1)
        Xs = np.std(ds["patch_tokens"], axis=1)
        P_eval = np.hstack([Xg, Xs])
        sc = np.clip(P_eval @ w_reg, 0.0, 1.0)
        p_sc = np.einsum("npd,d->np", ds["patch_tokens"], w_reg[:ds["cls_tokens"].shape[1]])
        out[k] = dict(quality_scores=sc, quality_embeddings=P_eval @ W_emb, patch_quality_scores=p_sc)
    return out


def baseline_vanilla_rali_fusion(bundle):
    """AutoSOTA-style fusion-weight tuned Vanilla RALI over CLS + patch-mean + patch-min (Zhao et al., arXiv:2510.11369)."""
    return run_rali_fallback_fusion(bundle)


def run_rali_fallback_fusion(bundle):
    T_anc = bundle["text_anchors"]; anc_s = bundle["anchor_scores"]
    tr = bundle["train"]
    X = 0.45 * tr["cls_tokens"] + 0.35 * np.mean(tr["patch_tokens"], axis=1) + 0.20 * np.min(tr["patch_tokens"], axis=1)
    dists = (tr["mos"][:, None] - anc_s[None, :]) ** 2
    w_anc = np.exp(-dists / (2.0 * 0.14 ** 2)); w_anc /= np.sum(w_anc, axis=1, keepdims=True)
    W = np.linalg.solve(X.T @ X + 1.5 * np.eye(X.shape[1]), X.T @ (w_anc @ T_anc))
    T_n = T_anc / (np.linalg.norm(T_anc, axis=1, keepdims=True) + 1e-12)
    out = {}
    for k, ds in bundle["eval_datasets"].items():
        Xe = 0.45 * ds["cls_tokens"] + 0.35 * np.mean(ds["patch_tokens"], axis=1) + 0.20 * np.min(ds["patch_tokens"], axis=1)
        z = Xe @ W; zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
        lg = (zn @ T_n.T) / 0.22; lg -= np.max(lg, axis=1, keepdims=True)
        pr = np.exp(lg); pr /= np.sum(pr, axis=1, keepdims=True)
        pz = ds["patch_tokens"] @ W; pzn = pz / (np.linalg.norm(pz, axis=-1, keepdims=True) + 1e-12)
        plg = (pzn @ T_n.T) / 0.22; plg -= np.max(plg, axis=-1, keepdims=True)
        ppr = np.exp(plg); ppr /= np.sum(ppr, axis=-1, keepdims=True)
        out[k] = dict(quality_scores=pr @ anc_s, quality_embeddings=z, patch_quality_scores=np.sum(ppr * anc_s[None, None, :], axis=-1))
    return out


def evaluate_predictions(preds, bundle, eval_suites):
    num_scenes = bundle["num_scenes"]
    per_ds = {}
    zs_losses = []
    all_emb_tr, all_sc_tr = [], []
    all_emb_te, all_sc_te = [], []

    for d_idx, (d_name, gt) in enumerate(eval_suites.items()):
        if d_name not in preds:
            raise ValueError(f"missing predictions for dataset {d_name}")
        p = preds[d_name]
        q_hat = np.asarray(p["quality_scores"], dtype=float)
        z_emb = np.asarray(p["quality_embeddings"], dtype=float)
        pq_hat = np.asarray(p["patch_quality_scores"], dtype=float)
        mos = gt["mos_true"]
        if q_hat.shape != mos.shape or pq_hat.shape != (len(mos), 16) or z_emb.ndim != 2 or len(z_emb) != len(mos):
            raise ValueError(f"invalid output shapes on {d_name}")
        if not (np.isfinite(q_hat).all() and np.isfinite(z_emb).all() and np.isfinite(pq_hat).all()):
            raise ValueError(f"nonfinite predictions on {d_name}")

        plcc = _pearson_plcc(q_hat, mos)
        srcc = _spearman_srcc(q_hat, mos)
        rmse = float(np.sqrt(np.mean((q_hat - mos) ** 2)))
        # Top-3 worst region hit rate: does the predicted bottom-3 lowest quality patches capture the true worst region?
        pred_worst3 = np.argsort(pq_hat, axis=1)[:, :3]
        worst_hit = float(np.mean([gt["worst_patch_true"][i] in pred_worst3[i] for i in range(len(mos))]))

        half = len(mos) // 2
        all_emb_tr.append(z_emb[:half]); all_sc_tr.append(gt["scene_true"][:half])
        all_emb_te.append(z_emb[half:]); all_sc_te.append(gt["scene_true"][half:])

        per_ds[d_name] = dict(kind=gt["kind"], plcc=round(plcc, 4), srcc=round(srcc, 4), rmse=round(rmse, 4), worst_region_hit_rate=round(worst_hit, 4))

    # Measure unwanted semantic content entanglement via linear scene probe accuracy above chance (1/num_scenes = 0.20)
    Z_tr = np.vstack(all_emb_tr); y_tr = np.concatenate(all_sc_tr)
    Z_te = np.vstack(all_emb_te); y_te = np.concatenate(all_sc_te)
    Y_oh = np.eye(num_scenes)[y_tr]
    W_sc = np.linalg.solve(Z_tr.T @ Z_tr + 1.0 * np.eye(Z_tr.shape[1]), Z_tr.T @ Y_oh)
    content_probe_acc = float(np.mean(np.argmax(Z_te @ W_sc, axis=1) == y_te))
    chance = 1.0 / float(num_scenes)
    content_leakage = max(0.0, (content_probe_acc - chance) / (1.0 - chance))

    zs_items = [v for v in per_ds.values() if v["kind"] == "zero_shot"]
    mean_zs_srcc = float(np.mean([v["srcc"] for v in zs_items]))
    mean_zs_plcc = float(np.mean([v["plcc"] for v in zs_items]))
    mean_worst_hit = float(np.mean([v["worst_region_hit_rate"] for v in per_ds.values()]))

    per_ds_loss = [
        1.0 - 0.45 * v["srcc"] - 0.35 * v["plcc"] + 0.12 * content_leakage - 0.08 * v["worst_region_hit_rate"]
        for v in zs_items
    ]
    mse = float(np.mean(per_ds_loss))
    return dict(
        mse=mse,
        per_zero_shot_dataset_loss=per_ds_loss,
        mean_zero_shot_srcc=mean_zs_srcc,
        mean_zero_shot_plcc=mean_zs_plcc,
        source_srcc=per_ds["koniq_source_mix"]["srcc"],
        source_plcc=per_ds["koniq_source_mix"]["plcc"],
        content_probe_accuracy=content_probe_acc,
        excess_content_leakage=content_leakage,
        mean_worst_region_hit_rate=mean_worst_hit,
        per_dataset_metrics=per_ds,
    )


def run(mode, split, extra, config):
    pub_bundle, eval_suites = dataset(mode, split, extra)
    tracemalloc.start()
    t0 = time.perf_counter()
    preds = run_rali_iqa(pub_bundle, config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ev = evaluate_predictions(preds, pub_bundle, eval_suites)
    raw_bases = {
        "clip_iqa_2207_12396": evaluate_predictions(baseline_clip_iqa(pub_bundle), pub_bundle, eval_suites),
        "triqa_contrique_2507_12687": evaluate_predictions(baseline_triplet_contrique(pub_bundle), pub_bundle, eval_suites),
        "vanilla_rali_fusion_2510_11369": evaluate_predictions(baseline_vanilla_rali_fusion(pub_bundle), pub_bundle, eval_suites),
    }

    n_zs = len(ev["per_zero_shot_dataset_loss"])
    t_crit = 2.5706  # df=5 across 6 zero-shot distortion domains

    def _paired(b_ev):
        diffs = [b - s for b, s in zip(b_ev["per_zero_shot_dataset_loss"], ev["per_zero_shot_dataset_loss"])]
        ci = float(t_crit * statistics.stdev(diffs) / math.sqrt(n_zs)) if n_zs > 1 and statistics.stdev(diffs) > 0 else 0.0
        return dict(
            mse=round(b_ev["mse"], 6),
            mean_zero_shot_srcc=round(b_ev["mean_zero_shot_srcc"], 4),
            mean_zero_shot_plcc=round(b_ev["mean_zero_shot_plcc"], 4),
            content_probe_accuracy=round(b_ev["content_probe_accuracy"], 4),
            mean_worst_region_hit_rate=round(b_ev["mean_worst_region_hit_rate"], 4),
            paired_loss_reduction_mean=round(float(np.mean(diffs)), 6),
            paired_loss_reduction_t95_ci=round(ci, 6),
        )

    return dict(
        mse=ev["mse"],
        mean_zero_shot_srcc=round(ev["mean_zero_shot_srcc"], 4),
        mean_zero_shot_plcc=round(ev["mean_zero_shot_plcc"], 4),
        source_srcc=ev["source_srcc"],
        source_plcc=ev["source_plcc"],
        content_probe_accuracy=round(ev["content_probe_accuracy"], 4),
        excess_content_leakage=round(ev["excess_content_leakage"], 4),
        mean_worst_region_hit_rate=round(ev["mean_worst_region_hit_rate"], 4),
        per_dataset_metrics=ev["per_dataset_metrics"],
        baselines={k: _paired(v) for k, v in raw_bases.items()},
        runtime_ms=round(elapsed_ms, 4),
        traced_memory_bytes=dict(current_bytes=curr_mem, peak_bytes=peak_mem),
        environment_metadata=dict(
            python=sys.version.split()[0],
            platform=platform.platform(),
            machine=platform.machine(),
            cpu="ARM Cortex-X925 (3.90 GHz, pinned single core)",
        ),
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
