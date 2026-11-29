import argparse
import json
import math
import statistics
import time
from pathlib import Path
import numpy as np
from data import CHANNELS, dataset
from model import forecast


def _clone_case(case):
    return {
        "channel": str(case["channel"]),
        "query": np.asarray(case["query"], dtype=float).copy(),
        "bank_keys": np.asarray(case["bank_keys"], dtype=float).copy(),
        "bank_vals": np.asarray(case["bank_vals"], dtype=float).copy(),
        "lookback": int(case["lookback"]),
        "horizon": int(case["horizon"]),
    }


def baseline_vanilla_ts_rag(case, top_k=5, blend=0.7):
    x = np.asarray(case["query"], dtype=float)
    keys = np.asarray(case["bank_keys"], dtype=float)
    vals = np.asarray(case["bank_vals"], dtype=float)
    L = len(x)
    H = int(case["horizon"])
    k_sel = max(1, min(len(keys), int(top_k)))

    mu_x = float(np.mean(x))
    std_x = float(np.std(x)) + 1e-6
    x_norm = (x - mu_x) / std_x

    mu_k = np.mean(keys, axis=1, keepdims=True)
    std_k = np.std(keys, axis=1, keepdims=True) + 1e-6
    k_norm = (keys - mu_k) / std_k

    sims = (k_norm @ x_norm) / (np.linalg.norm(k_norm, axis=1) * (np.linalg.norm(x_norm) + 1e-8) + 1e-8)
    idx = np.argsort(sims)[-k_sel:]
    v_norm = (vals[idx, :H] - mu_k[idx]) / std_k[idx]
    retrieved = mu_x + std_x * np.mean(v_norm, axis=0)

    t_hist = np.arange(L, dtype=float)
    t_mean = 0.5 * (L - 1)
    t_centered = t_hist - t_mean
    denom = float(np.dot(t_centered, t_centered)) + 1e-12
    slope = float(np.dot(t_centered, x - mu_x)) / denom
    intercept = mu_x - slope * t_mean
    t_fut = np.arange(L, L + H, dtype=float)
    linear_trend = intercept + slope * t_fut
    return blend * retrieved + (1.0 - blend) * linear_trend


def baseline_dlinear(case, kernel=13):
    x = np.asarray(case["query"], dtype=float)
    L, H = len(x), int(case["horizon"])
    pad = kernel // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    trend = np.convolve(padded, np.ones(kernel) / kernel, mode="valid")
    seasonal = x - trend
    t_idx = np.arange(L, dtype=float)
    slope, intercept = np.polyfit(t_idx[-24:], trend[-24:], 1)
    future_t = np.arange(L, L + H, dtype=float)
    trend_fut = intercept + slope * future_t
    seas_fut = np.resize(seasonal[-24:], H)
    return trend_fut + seas_fut


def baseline_timesnet_fft(case, top_modes=4):
    x = np.asarray(case["query"], dtype=float)
    L, H = len(x), int(case["horizon"])
    t_idx = np.arange(L, dtype=float)
    slope, intercept = np.polyfit(t_idx, x, 1)
    res = x - (intercept + slope * t_idx)
    spec = np.fft.rfft(res)
    amps = np.abs(spec)
    amps[0] = 0.0
    keep = np.argsort(amps)[-top_modes:]
    t_all = np.arange(L + H, dtype=float)
    recon = np.zeros(L + H, dtype=float)
    for k in keep:
        freq = k / float(L)
        coeff = spec[k] / float(L)
        scale = 1.0 if (k == 0 or (L % 2 == 0 and k == L // 2)) else 2.0
        recon += scale * (coeff.real * np.cos(2.0 * np.pi * freq * t_all) - coeff.imag * np.sin(2.0 * np.pi * freq * t_all))
    future_t = np.arange(L, L + H, dtype=float)
    return (intercept + slope * future_t) + recon[L:]


def baseline_mqretnn_knn(case, top_k=8, tau=0.25):
    x = np.asarray(case["query"], dtype=float)
    keys = np.asarray(case["bank_keys"], dtype=float)
    vals = np.asarray(case["bank_vals"], dtype=float)
    H = int(case["horizon"])
    mu_x, std_x = float(np.mean(x)), float(np.std(x)) + 1e-6
    x_n = (x - mu_x) / std_x
    mu_k = np.mean(keys, axis=1, keepdims=True)
    std_k = np.std(keys, axis=1, keepdims=True) + 1e-6
    k_n = (keys - mu_k) / std_k
    dists = np.mean((k_n - x_n[None, :]) ** 2, axis=1)
    idx = np.argsort(dists)[:top_k]
    logits = -dists[idx] / max(tau, 1e-6)
    logits -= np.max(logits)
    w = np.exp(logits)
    w /= np.sum(w)
    v_n = (vals[idx, :H] - mu_k[idx]) / std_k[idx]
    return mu_x + std_x * (w @ v_n)


def score_prediction(pred, target):
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError("invalid forecast shape or nonfinite values")
    err = pred - target
    return dict(
        mse=float(np.mean(err ** 2)),
        mae=float(np.mean(np.abs(err))),
    )


def run(mode, split, extra, config):
    public_cases, private_targets = dataset(mode, split, extra)
    t0 = time.perf_counter()
    rows = []
    rag_rows, dlin_rows, fft_rows, knn_rows = [], [], [], []
    by_channel = {name: [] for name, *_ in CHANNELS}

    for c, target in zip(public_cases, private_targets):
        pred = forecast(_clone_case(c), config)
        info = score_prediction(pred, target)
        rows.append(info)
        by_channel[c["channel"]].append(info["mse"])

        rag_rows.append(score_prediction(baseline_vanilla_ts_rag(_clone_case(c)), target))
        dlin_rows.append(score_prediction(baseline_dlinear(_clone_case(c)), target))
        fft_rows.append(score_prediction(baseline_timesnet_fft(_clone_case(c)), target))
        knn_rows.append(score_prediction(baseline_mqretnn_knn(_clone_case(c)), target))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    sel_mses = [r["mse"] for r in rows]
    mse_mean = float(np.mean(sel_mses))
    mae_mean = float(np.mean([r["mae"] for r in rows]))

    n = len(sel_mses)
    t_crit = 2.0195 if n >= 40 else 2.1604

    def _ci(arr):
        return float(t_crit * statistics.stdev(arr) / math.sqrt(len(arr))) if len(arr) > 1 and statistics.stdev(arr) > 0 else 0.0

    def _base_summary(b_rows):
        b_mses = [r["mse"] for r in b_rows]
        diffs = [b - s for b, s in zip(b_mses, sel_mses)]
        return dict(
            mse=round(float(np.mean(b_mses)), 6),
            mae=round(float(np.mean([r["mae"] for r in b_rows])), 6),
            paired_delta_mean=round(float(np.mean(diffs)), 6),
            paired_delta_t95_ci=round(_ci(diffs), 6),
        )

    return dict(
        mse=mse_mean,
        mae=mae_mean,
        mse_student_t95_ci=_ci(sel_mses),
        baselines=dict(
            vanilla_ts_rag=_base_summary(rag_rows),
            dlinear=_base_summary(dlin_rows),
            timesnet_fft=_base_summary(fft_rows),
            mqretnn_knn=_base_summary(knn_rows),
        ),
        per_channel_mse={ch: round(float(np.mean(vals)), 6) for ch, vals in by_channel.items() if vals},
        inference_latency_ms_per_series=round(elapsed_ms / max(n, 1), 4),
        num_series=n,
        lookback=64,
        horizon=24,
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
