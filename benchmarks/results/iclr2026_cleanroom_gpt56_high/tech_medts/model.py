"""Phase/covariance graph core for multi-channel medical time series.

The implementation is deliberately NumPy-only. Every statistic used to scale,
select, or classify features is estimated inside its cohort's training split.
"""
import numpy as np


_DEFAULT_TOGGLES = {
    "use_temporal_statistics": True,
    "use_band_power": True,
    "use_residual_morphology": True,
    "use_shrinkage_covariance": True,
    "use_zero_lag_correlation": True,
    "use_lagged_cross_correlation": True,
    "use_complex_phase": True,
    "use_sample_adaptive_adjacency": True,
    "use_message_passing": True,
    "use_attention_core": True,
    "preserve_channel_identity": True,
    "use_class_balance": True,
    "use_residual_mlp": True,
}


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -60.0, 0.0))
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def _validate_cohort(cohort):
    xtr = np.asarray(cohort["X_train"], dtype=np.float64)
    xev = np.asarray(cohort["X_eval"], dtype=np.float64)
    y = np.asarray(cohort["y_train"])
    k = int(cohort["num_classes"])
    if xtr.ndim != 3 or xev.ndim != 3 or xtr.shape[1:] != xev.shape[1:]:
        raise ValueError("X_train and X_eval must be compatible (N, C, T) arrays")
    if len(xtr) == 0 or xtr.shape[1] == 0 or xtr.shape[2] == 0 or len(y) != len(xtr):
        raise ValueError("the training split and all signal dimensions must be nonempty")
    if k < 1 or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("num_classes must be positive and labels must be integers")
    y = y.astype(np.int64, copy=False)
    if np.any(y < 0) or np.any(y >= k):
        raise ValueError("training labels lie outside [0, num_classes)")
    if not np.isfinite(xtr).all() or not np.isfinite(xev).all():
        raise ValueError("signals must contain only finite values")
    return xtr, y, xev, k


def _normalise_signals(x):
    centered = x - np.mean(x, axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1e-8)
    return centered / scale, centered, scale


def _node_features(x, xn, centered, scale, toggles):
    blocks = []
    if toggles["use_temporal_statistics"]:
        q10, q25, q50, q75, q90 = np.quantile(x, [0.10, 0.25, 0.50, 0.75, 0.90], axis=-1)
        skew = np.mean(xn ** 3, axis=-1)
        kurt = np.mean(xn ** 4, axis=-1) - 3.0
        slope = np.mean(xn * np.linspace(-1.0, 1.0, x.shape[-1]), axis=-1)
        blocks.append(np.stack([
            np.mean(x, axis=-1), np.log1p(scale[..., 0]), q50,
            q75 - q25, q90 - q10, skew, kurt, slope,
        ], axis=-1))

    if toggles["use_band_power"]:
        power = np.abs(np.fft.rfft(xn, axis=-1)) ** 2
        f = power.shape[-1]
        cuts = (1, max(2, int(np.ceil(f * 0.16))),
                max(3, int(np.ceil(f * 0.40))), f)
        band = []
        total = np.sum(power[..., 1:], axis=-1) + 1e-8
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            lo = min(lo, max(0, f - 1))
            hi = min(max(lo + 1, hi), f)
            band.append(np.log1p(np.sum(power[..., lo:hi], axis=-1)) - np.log1p(total))
        blocks.append(np.stack(band, axis=-1))

    if toggles["use_residual_morphology"]:
        if x.shape[-1] >= 3:
            smooth = np.empty_like(xn)
            smooth[..., 0] = (2.0 * xn[..., 0] + xn[..., 1]) / 3.0
            smooth[..., -1] = (xn[..., -2] + 2.0 * xn[..., -1]) / 3.0
            smooth[..., 1:-1] = (xn[..., :-2] + xn[..., 1:-1] + xn[..., 2:]) / 3.0
        else:
            smooth = np.mean(xn, axis=-1, keepdims=True) + np.zeros_like(xn)
        residual = xn - smooth
        diff = np.diff(xn, axis=-1) if x.shape[-1] > 1 else np.zeros_like(xn)
        blocks.append(np.stack([
            np.sqrt(np.mean(residual ** 2, axis=-1) + 1e-8),
            np.mean(np.abs(diff), axis=-1),
            np.sqrt(np.mean(diff ** 2, axis=-1) + 1e-8),
            np.max(np.abs(residual), axis=-1),
        ], axis=-1))

    if not blocks:
        blocks.append(np.ones(x.shape[:2] + (1,), dtype=np.float64))
    return np.concatenate(blocks, axis=-1)


def _edge_features(xn, centered, scale, lags, shrinkage, toggles):
    n, c, t = xn.shape
    edge = {}
    graph_terms = []
    if toggles["use_shrinkage_covariance"]:
        cov = np.einsum("nct,ndt->ncd", centered, centered) / float(max(1, t))
        record_var = np.mean(scale[..., 0] ** 2, axis=1)[:, None, None] + 1e-8
        cov = cov / record_var
        diagonal = np.zeros_like(cov)
        ind = np.arange(c)
        diagonal[:, ind, ind] = cov[:, ind, ind]
        cov = (1.0 - shrinkage) * cov + shrinkage * diagonal
        edge["cov"] = cov
        denom = np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 1e-8))
        graph_terms.append(np.abs(cov / (denom[:, :, None] * denom[:, None, :] + 1e-8)))

    if toggles["use_zero_lag_correlation"]:
        corr = np.einsum("nct,ndt->ncd", xn, xn) / float(max(1, t))
        corr = np.clip(corr, -1.0, 1.0)
        edge["corr"] = corr
        graph_terms.append(np.abs(corr))

    if toggles["use_lagged_cross_correlation"]:
        lag_mats = []
        for lag in lags:
            lag = int(lag)
            if lag == 0:
                a, b = xn, xn
            elif abs(lag) >= t:
                lag_mats.append(np.zeros((n, c, c), dtype=np.float64))
                continue
            elif lag > 0:
                a, b = xn[..., :-lag], xn[..., lag:]
            else:
                q = -lag
                a, b = xn[..., q:], xn[..., :-q]
            lag_mats.append(np.einsum("nct,ndt->ncd", a, b) / float(max(1, a.shape[-1])))
        edge["lag"] = np.clip(np.stack(lag_mats, axis=1), -1.0, 1.0)
        graph_terms.append(np.mean(np.abs(edge["lag"]), axis=1))

    if toggles["use_complex_phase"]:
        z = np.fft.rfft(xn, axis=-1)[..., 1:]
        z = z / (np.abs(z) + 1e-8)
        f = z.shape[-1]
        phase_bands = []
        if f == 0:
            phase_bands = [np.zeros((n, c, c), dtype=np.complex128)] * 3
        else:
            bounds = [0, max(1, int(np.ceil(0.16 * f))),
                      max(2, int(np.ceil(0.40 * f))), f]
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                lo = min(lo, f - 1)
                hi = min(max(lo + 1, hi), f)
                zb = z[..., lo:hi]
                phase_bands.append(np.einsum("ncf,ndf->ncd", zb, np.conj(zb)) / float(hi - lo))
        phase = np.stack(phase_bands, axis=1)
        edge["phase_real"] = phase.real
        edge["phase_imag"] = phase.imag
        graph_terms.append(np.mean(np.abs(phase), axis=1))

    score = (np.mean(np.stack(graph_terms, axis=0), axis=0) if graph_terms
             else np.ones((n, c, c), dtype=np.float64))
    ind = np.arange(c)
    score[:, ind, ind] = 0.0
    edge["score"] = score
    return edge


def _topk(matrix, k):
    """Symmetric nonnegative top-k graph, accepting (C,C) or (N,C,C)."""
    m = np.maximum(np.asarray(matrix, dtype=np.float64), 0.0)
    single = m.ndim == 2
    if single:
        m = m[None]
    _, c, _ = m.shape
    out = np.zeros_like(m)
    keep = min(max(1, int(k)), max(1, c - 1))
    if c > 1:
        idx = np.argpartition(m, c - keep, axis=2)[:, :, c - keep:]
        np.put_along_axis(out, idx, np.take_along_axis(m, idx, axis=2), axis=2)
        out = np.maximum(out, np.swapaxes(out, 1, 2))
    ind = np.arange(c)
    out[:, ind, ind] = 1.0
    out /= np.maximum(np.sum(out, axis=2, keepdims=True), 1e-8)
    return out[0] if single else out


def _upper_triangle_blocks(edge, toggles):
    c = edge["score"].shape[-1]
    if c < 2:
        return []
    iu = np.triu_indices(c, 1)
    blocks = []
    if toggles["use_shrinkage_covariance"]:
        blocks.append(edge["cov"][:, iu[0], iu[1]])
    if toggles["use_zero_lag_correlation"]:
        blocks.append(edge["corr"][:, iu[0], iu[1]])
    if toggles["use_lagged_cross_correlation"]:
        lag = edge["lag"][:, :, iu[0], iu[1]]
        # Keep each signed lag coordinate: averaging +/- lags would erase direction.
        blocks.append(lag.reshape(lag.shape[0], lag.shape[1] * lag.shape[2]))
        blocks.append(np.max(np.abs(lag), axis=1))
    if toggles["use_complex_phase"]:
        for key in ("phase_real", "phase_imag"):
            val = edge[key][:, :, iu[0], iu[1]]
            # Real and imaginary coherence in every band retain phase orientation.
            blocks.append(val.reshape(val.shape[0], val.shape[1] * val.shape[2]))
    return blocks


def _make_features(x, toggles, cfg, template_score=None):
    xn, centered, scale = _normalise_signals(x)
    nodes = _node_features(x, xn, centered, scale, toggles)
    lags = cfg.get("lags", [-8, -4, -2, 0, 2, 4, 8])
    if not isinstance(lags, (list, tuple)) or len(lags) == 0:
        raise ValueError("lags must be a nonempty list")
    shrinkage = float(cfg.get("covariance_shrinkage", 0.15))
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("covariance_shrinkage must lie in [0, 1]")
    edge = _edge_features(xn, centered, scale, lags, shrinkage, toggles)
    if template_score is None:
        template_score = np.mean(edge["score"], axis=0)
    fixed = np.broadcast_to(template_score, edge["score"].shape)
    if toggles["use_sample_adaptive_adjacency"]:
        mix = float(cfg.get("adaptive_mix", 0.55))
        if not 0.0 <= mix <= 1.0:
            raise ValueError("adaptive_mix must lie in [0, 1]")
        score = (1.0 - mix) * fixed + mix * edge["score"]
    else:
        score = fixed
    adjacency = _topk(score, int(cfg.get("top_k", 4)))

    node_levels = [nodes]
    if toggles["use_message_passing"]:
        h = nodes
        for _ in range(max(0, int(cfg.get("message_passing_layers", 2)))):
            message = np.einsum("ncd,ndh->nch", adjacency, h)
            h = np.tanh(0.5 * h + 0.5 * message)
            node_levels.append(h)
    enriched = np.concatenate(node_levels, axis=-1)

    degree = np.sum(score, axis=2)
    if toggles["use_attention_core"]:
        temperature = max(0.05, float(cfg.get("attention_temperature", 0.7)))
        weights = _softmax(degree / temperature)
    else:
        weights = np.full_like(degree, 1.0 / degree.shape[1])
    core_nodes = np.einsum("nc,nch->nh", weights, enriched)
    core_series = np.einsum("nc,nct->nt", weights, xn)
    core_spec = np.abs(np.fft.rfft(core_series, axis=-1))
    core_spec = core_spec[:, 1:min(17, core_spec.shape[1])]
    core_shape = np.stack([
        np.mean(core_series, axis=1), np.std(core_series, axis=1),
        (np.mean(np.abs(np.diff(core_series, axis=1)), axis=1)
         if core_series.shape[1] > 1 else np.zeros(len(x))),
        np.max(np.abs(core_series), axis=1),
    ], axis=1)

    blocks = [core_nodes, core_shape, core_spec, degree,
              np.mean(edge["score"], axis=2), np.std(edge["score"], axis=2)]
    if toggles["preserve_channel_identity"]:
        blocks.append(enriched.reshape(len(x), enriched.shape[1] * enriched.shape[2]))
        blocks.extend(_upper_triangle_blocks(edge, toggles))
    else:
        blocks.extend([np.mean(enriched, axis=1), np.std(enriched, axis=1)])
    phi = np.concatenate([b for b in blocks if b.shape[1] > 0], axis=1)
    return phi, template_score


def _select_and_scale(train, evaluate, y, max_features):
    mu = np.mean(train, axis=0)
    sd = np.std(train, axis=0)
    valid = np.isfinite(mu) & np.isfinite(sd) & (sd > 1e-9)
    if not np.any(valid):
        return np.zeros((len(train), 1)), np.zeros((len(evaluate), 1))
    train, evaluate, mu, sd = train[:, valid], evaluate[:, valid], mu[valid], sd[valid]
    ztr = np.clip((train - mu) / sd, -12.0, 12.0)
    zev = np.clip((evaluate - mu) / sd, -12.0, 12.0)
    if ztr.shape[1] > max_features:
        grand = np.mean(ztr, axis=0)
        between = np.zeros(ztr.shape[1])
        within = np.zeros(ztr.shape[1])
        for label in np.unique(y):
            part = ztr[y == label]
            cm = np.mean(part, axis=0)
            between += len(part) * (cm - grand) ** 2
            within += np.sum((part - cm) ** 2, axis=0)
        score = between / (within + 1e-6)
        chosen = np.sort(np.argpartition(score, -max_features)[-max_features:])
        ztr, zev = ztr[:, chosen], zev[:, chosen]
    return ztr, zev


def _ridge_classifier(x, y, xe, k, ridge, balanced):
    counts = np.bincount(y, minlength=k).astype(np.float64)
    weights = 1.0 / np.maximum(counts[y], 1.0) if balanced else np.ones(len(y))
    weights *= len(y) / np.sum(weights)
    xa = np.column_stack([x, np.ones(len(x))])
    xea = np.column_stack([xe, np.ones(len(xe))])
    target = np.eye(k)[y]
    reg = ridge * np.eye(xa.shape[1])
    reg[-1, -1] = 0.0
    a = xa.T @ (weights[:, None] * xa) + reg
    b = xa.T @ (weights[:, None] * target)
    w = np.linalg.solve(a + 1e-8 * np.eye(len(a)), b)
    return _softmax(xea @ w)


def _residual_mlp(x, y, xe, k, cfg, balanced, seed):
    n, d = x.shape
    hidden = max(4, int(cfg.get("hidden_width", 24)))
    epochs = max(1, int(cfg.get("epochs", 140)))
    lr = float(cfg.get("learning_rate", 0.018))
    wd = max(0.0, float(cfg.get("weight_decay", 0.012)))
    if lr <= 0.0:
        raise ValueError("learning_rate must be positive")
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, np.sqrt(1.0 / max(1, d)), (d, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(0.0, 0.02, (hidden, k))
    ws = np.zeros((d, k))
    counts = np.bincount(y, minlength=k).astype(np.float64)
    prior = (counts + 0.5) / (len(y) + 0.5 * k)
    bo = np.log(prior)
    sample_w = 1.0 / np.maximum(counts[y], 1.0) if balanced else np.ones(n)
    sample_w *= n / np.sum(sample_w)
    target = np.eye(k)[y]
    params = [w1, b1, w2, ws, bo]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2 = 0.9, 0.999
    for step in range(1, epochs + 1):
        h = np.tanh(x @ w1 + b1)
        p = _softmax(h @ w2 + x @ ws + bo)
        dz = (p - target) * sample_w[:, None] / float(n)
        dh = (dz @ w2.T) * (1.0 - h * h)
        grads = [x.T @ dh + wd * w1, np.sum(dh, axis=0),
                 h.T @ dz + wd * w2, x.T @ dz + wd * ws, np.sum(dz, axis=0)]
        for j, (param, grad) in enumerate(zip(params, grads)):
            np.clip(grad, -5.0, 5.0, out=grad)
            m[j] = beta1 * m[j] + (1.0 - beta1) * grad
            v[j] = beta2 * v[j] + (1.0 - beta2) * grad * grad
            param -= lr * (m[j] / (1.0 - beta1 ** step)) / (
                np.sqrt(v[j] / (1.0 - beta2 ** step)) + 1e-8)
    he = np.tanh(xe @ w1 + b1)
    return _softmax(he @ w2 + xe @ ws + bo)


def run_tech_medts(bundle, config=None):
    """Fit one phase/covariance graph classifier per cohort."""
    cfg = dict(config or {})
    channel_cfg = cfg.get("channel_encoder", {})
    graph_cfg = cfg.get("graph", {})
    if "lags" not in cfg and "lags" in channel_cfg:
        cfg["lags"] = channel_cfg["lags"]
    for key in ("top_k", "message_passing_layers"):
        if key not in cfg and key in graph_cfg:
            cfg[key] = graph_cfg[key]
    toggles = dict(_DEFAULT_TOGGLES)
    if graph_cfg.get("adjacency") == "cohort_template":
        toggles["use_sample_adaptive_adjacency"] = False
    if graph_cfg.get("aggregation") == "uniform_channel_mean":
        toggles["use_attention_core"] = False
    if "preserve_channel_identity" in graph_cfg:
        toggles["preserve_channel_identity"] = bool(graph_cfg["preserve_channel_identity"])
    if cfg.get("classifier") in ("ridge", "linear_ridge"):
        toggles["use_residual_mlp"] = False
    if cfg.get("loss") in ("cross_entropy", "unweighted_cross_entropy"):
        toggles["use_class_balance"] = False
    toggles.update(cfg.get("toggles", {}))
    for key in toggles:
        toggles[key] = bool(cfg[key]) if key in cfg else bool(toggles[key])
    max_features = max(8, int(cfg.get("max_features", 256)))
    seed = int(cfg.get("seed", 1729))
    outputs = {}
    for cohort_index, (name, cohort) in enumerate(bundle["cohorts"].items()):
        xtr, y, xev, k = _validate_cohort(cohort)
        train_phi, template = _make_features(xtr, toggles, cfg)
        eval_phi, _ = _make_features(xev, toggles, cfg, template_score=template)
        train_phi, eval_phi = _select_and_scale(train_phi, eval_phi, y, max_features)
        if toggles["use_residual_mlp"]:
            probs = _residual_mlp(train_phi, y, eval_phi, k, cfg,
                                  toggles["use_class_balance"], seed + 1009 * cohort_index)
        else:
            ridge = max(1e-8, float(cfg.get("ridge", 2.0)))
            probs = _ridge_classifier(train_phi, y, eval_phi, k, ridge,
                                      toggles["use_class_balance"])
        if probs.shape != (len(xev), k) or not np.isfinite(probs).all():
            raise FloatingPointError("classifier produced invalid probabilities")
        probs = np.maximum(probs, 1e-12)
        probs /= np.sum(probs, axis=1, keepdims=True)
        outputs[name] = {"probs": probs}
    return outputs
