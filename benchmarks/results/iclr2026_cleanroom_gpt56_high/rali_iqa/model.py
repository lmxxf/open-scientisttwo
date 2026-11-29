"""Cross-fitted robust convex ensemble for source-only RALI-IQA.

The standardized dual-kernel and episodic token-domain members are fitted
independently. Only scalar predictions and source-derived uncertainty meet in
the convex stacker. Every fitted statistic comes from ``bundle['train']``.
"""
import numpy as np


_EPS = 1e-12
_DUAL = "standardized_dual_kernel_rali"
_EPISODIC = "episodic_token_domain_generalization"
_DOMAINS = ("localized_patch_dropout", "patch_noise_scale",
            "global_feature_affine_shift")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(name, value, rank, finite=True):
    x = np.asarray(value, dtype=np.float64)
    _require(x.ndim == rank, "%s must have rank %d" % (name, rank))
    if finite and not np.all(np.isfinite(x)):
        raise ValueError("%s contains non-finite values" % name)
    return x


def _softmax(logits):
    if logits.shape[0] == 0:
        return np.empty_like(logits)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(np.clip(shifted, -700.0, 0.0))
    total = np.sum(values, axis=1, keepdims=True)
    _require(np.all(np.isfinite(total)) and np.all(total > 0.0),
             "softmax normalization is degenerate")
    return values / total


def _ridge(x, y, ridge, weights=None, intercept=True):
    """Weighted centered ridge using the smaller primal/dual system."""
    _require(np.isfinite(ridge) and ridge > 0.0,
             "ridge must be finite and strictly positive")
    n, d = x.shape
    _require(n > 0, "ridge requires at least one sample")
    if weights is None:
        weights = np.full(n, 1.0 / n)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        _require(weights.shape == (n,) and np.all(weights >= 0.0) and
                 np.all(np.isfinite(weights)) and np.sum(weights) > 0.0,
                 "ridge weights are invalid")
        weights = weights / np.sum(weights)
    xm = weights @ x if intercept else np.zeros(d)
    ym = weights @ y if intercept else np.zeros(y.shape[1])
    root = np.sqrt(weights)[:, None]
    xw, yw = (x - xm) * root, (y - ym) * root
    try:
        if n < d:
            coef = xw.T @ np.linalg.solve(xw @ xw.T + ridge * np.eye(n), yw)
        else:
            coef = np.linalg.solve(xw.T @ xw + ridge * np.eye(d), xw.T @ yw)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError("ridge system solve failed explicitly") from exc
    return coef, ym - xm @ coef


def _sqdist(a, b):
    value = (np.sum(a * a, axis=1)[:, None] +
             np.sum(b * b, axis=1)[None, :] - 2.0 * (a @ b.T))
    return np.maximum(value, 0.0)


def _validate(bundle, finite):
    required = {"d_v", "d_text", "text_anchors", "anchor_scores", "train",
                "eval_datasets"}
    _require(not (required - set(bundle)),
             "bundle is missing keys: %s" % sorted(required - set(bundle)))
    d_v, d_text = int(bundle["d_v"]), int(bundle["d_text"])
    _require(d_v > 0 and d_text > 0, "d_v and d_text must be positive")
    anchors = _array("text_anchors", bundle["text_anchors"], 2, finite)
    scores = _array("anchor_scores", bundle["anchor_scores"], 1, finite)
    _require(anchors.shape == (scores.size, d_text) and scores.size >= 2,
             "anchor dimensions are invalid")
    norms = np.linalg.norm(anchors, axis=1)
    _require(np.all(np.isfinite(norms)) and np.all(norms > _EPS),
             "text anchors must have finite nonzero norms")
    tr = bundle["train"]
    tc = _array("train.cls_tokens", tr["cls_tokens"], 2, finite)
    tp = _array("train.patch_tokens", tr["patch_tokens"], 3, finite)
    mos = _array("train.mos", tr["mos"], 1, finite)
    _require(tc.shape[0] == tp.shape[0] == mos.size and mos.size > 0,
             "training sample counts are invalid")
    _require(tc.shape[1] == d_v and tp.shape[1] > 0 and tp.shape[2] == d_v,
             "training token dimensions are invalid")
    datasets = {}
    for name, part in bundle["eval_datasets"].items():
        ec = _array("%s.cls_tokens" % name, part["cls_tokens"], 2, finite)
        ep = _array("%s.patch_tokens" % name, part["patch_tokens"], 3, finite)
        _require(ec.shape == (ep.shape[0], d_v) and
                 ep.shape[1:] == (tp.shape[1], d_v),
                 "evaluation dataset %r has incompatible dimensions" % name)
        datasets[name] = (ec, ep)
    return anchors, scores, tc, tp, mos, datasets


def _active_domains(cfg):
    requested = tuple(cfg.get("pseudo_domains", _DOMAINS))
    unknown = set(requested) - set(_DOMAINS)
    _require(not unknown, "unknown pseudo_domains: %s" % sorted(unknown))
    active = []
    for name in requested:
        enabled = bool(cfg.get("enable_" + name, True))
        enabled = enabled and bool(cfg.get("use_" + name, True))
        if enabled and name not in active:
            active.append(name)
    return active


class _DomainViews:
    """Deterministic perturbations scaled only by source-token statistics."""

    def __init__(self, cls, patch, cfg):
        self.cfg = cfg
        self.domains = _active_domains(cfg)
        joined = np.concatenate((cls, patch.reshape(-1, cls.shape[1])), axis=0)
        scale = np.std(joined, axis=0)
        positive = scale[scale > _EPS]
        floor = 0.05 * float(np.median(positive)) if positive.size else 1.0
        self.scale = np.maximum(scale, max(floor, _EPS))

    def transform(self, cls, patch, domain, severity, variant):
        c, p = cls.copy(), patch.copy()
        if domain == "clean":
            return c, p
        _require(domain in self.domains,
                 "disabled or unknown pseudo-domain %r" % domain)
        severity = float(severity)
        _require(np.isfinite(severity) and severity >= 0.0,
                 "pseudo-domain severity must be finite and nonnegative")
        if domain == "localized_patch_dropout":
            count = max(1, min(p.shape[1],
                               int(np.ceil(p.shape[1] * severity))))
            mean = np.mean(p, axis=1, keepdims=True)
            for row in range(p.shape[0]):
                start = (row * 3 + int(variant) * 5) % p.shape[1]
                ids = (start + np.arange(count)) % p.shape[1]
                p[row, ids] = mean[row]
        elif domain == "patch_noise_scale":
            pi = np.arange(p.shape[1], dtype=np.float64)[None, :, None]
            di = np.arange(p.shape[2], dtype=np.float64)[None, None, :]
            noise = np.sin((pi + 1.0) * 1.61803398875 +
                           (di + 1.0) * 0.071 + (variant + 1.0) * 0.73)
            p = p + severity * noise * self.scale[None, None, :]
        elif domain == "global_feature_affine_shift":
            di = np.arange(c.shape[1], dtype=np.float64)
            mult = 1.0 + severity * np.sin((di + 1.0) * 0.173 + variant)
            shift = 0.35 * severity * self.scale * np.cos(
                (di + variant + 1.0) * 0.119)
            c = c * mult[None, :] + shift[None, :]
            p = p * mult[None, None, :] + shift[None, None, :]
        return c, p

    def source_domains(self, cls, patch):
        result = [("clean", cls, patch)]
        severity = {
            "localized_patch_dropout": float(self.cfg.get(
                "localized_patch_dropout_fraction", 0.125)),
            "patch_noise_scale": float(self.cfg.get(
                "pseudo_patch_noise_scale", 0.08)),
            "global_feature_affine_shift": float(self.cfg.get(
                "global_feature_affine_shift_scale", 0.07)),
        }
        for i, domain in enumerate(self.domains):
            c, p = self.transform(cls, patch, domain, severity[domain], i + 1)
            result.append((domain, c, p))
        return result

    def inference_views(self, cls, patch, count):
        result = [("clean", cls, patch)]
        if count <= 1 or not self.domains:
            return result
        severity = float(self.cfg.get("inference_severity", 0.055))
        i = 0
        while len(result) < count:
            domain = self.domains[i % len(self.domains)]
            variant = i // len(self.domains) + 1
            c, p = self.transform(cls, patch, domain, severity, variant)
            result.append((domain, c, p))
            i += 1
        return result


def _anchor_targets(mos, anchors, scores, bandwidth):
    _require(np.isfinite(bandwidth) and bandwidth > 0.0,
             "anchor bandwidth must be finite and positive")
    logits = -((mos[:, None] - scores[None, :]) ** 2) / (2 * bandwidth ** 2)
    return _softmax(logits) @ anchors


class _DualKernelMember:
    """Standardized linear plus Nyström-RBF RALI member."""

    def __init__(self, cls, patch, mos, anchors, scores, cfg):
        self.cfg = cfg
        self.anchors = anchors / np.linalg.norm(anchors, axis=1, keepdims=True)
        self.scores = scores
        self.temperature = float(cfg.get("dual_temperature",
                                         cfg.get("temperature", 0.25)))
        _require(np.isfinite(self.temperature) and self.temperature > 0,
                 "dual temperature must be finite and positive")
        self.alpha = float(cfg.get("dual_alpha_cls", cfg.get("alpha_cls", 0.6)))
        _require(0 <= self.alpha <= 1, "dual_alpha_cls must lie in [0, 1]")
        raw = self._visual(cls, patch)
        self.mean = np.mean(raw, axis=0, keepdims=True)
        std = np.sqrt(np.mean((raw - self.mean) ** 2, axis=0, keepdims=True))
        floor = float(cfg.get("dual_variance_floor", 1e-8))
        _require(np.isfinite(floor) and floor > 0,
                 "dual_variance_floor must be positive")
        self.scale = np.where(std > floor, std, 1.0)
        self.train_x = (raw - self.mean) / self.scale
        self.use_linear = bool(cfg.get("enable_dual_linear_kernel", True))
        self.use_rbf = bool(cfg.get("enable_dual_rbf_kernel", True))
        _require(self.use_linear or self.use_rbf,
                 "dual member requires a linear or RBF kernel")
        self.rank = max(1, int(cfg.get("dual_nystrom_max_rank", 512)))
        target = _anchor_targets(
            mos, anchors, scores, float(cfg.get(
                "dual_anchor_bandwidth", cfg.get("anchor_bandwidth", 0.15))))
        if self.use_rbf:
            _require(self.train_x.shape[0] >= 2,
                     "dual RBF member requires at least two source samples")
            d2 = _sqdist(self.train_x, self.train_x)
            upper = d2[np.triu_indices(self.train_x.shape[0], 1)]
            positive = upper[upper > 0]
            _require(positive.size > 0,
                     "dual RBF bandwidth is undefined for coincident samples")
            median = float(np.sqrt(np.median(positive)))
            spec = cfg.get("dual_rbf_bandwidth", "source_cv_median_grid")
            bandwidths = ([median * v for v in (0.5, 1.0, 2.0)]
                          if spec == "source_cv_median_grid" else [float(spec)])
        else:
            bandwidths = [1.0]
        ridges = [float(v) for v in cfg.get(
            "dual_ridge_grid", (0.01, 0.1, 1.0, 10.0))]
        _require(ridges and all(np.isfinite(v) and v > 0 for v in ridges),
                 "dual_ridge_grid must contain positive finite values")
        candidates = []
        for bandwidth in bandwidths:
            phi = self._features(self.train_x, bandwidth)
            if bool(cfg.get("enable_dual_source_gcv", True)):
                gcv = self._gcv(phi, target, ridges)
                candidates.extend((value, bandwidth, ridge, phi)
                                  for value, ridge in zip(gcv, ridges))
            else:
                ridge = float(cfg.get("dual_ridge", ridges[0]))
                candidates.append((0.0, bandwidth, ridge, phi))
        _, self.bandwidth, ridge, phi = min(
            candidates, key=lambda item: (item[0], item[1], item[2]))
        self.phi_mean = np.mean(phi, axis=0, keepdims=True)
        self.offset = np.mean(target, axis=0)
        self.coef, _ = _ridge(phi - self.phi_mean, target - self.offset,
                              ridge, intercept=False)

    def _visual(self, cls, patch):
        return self.alpha * cls + (1 - self.alpha) * np.mean(patch, axis=1)

    def _nystrom(self, other, bandwidth):
        n, rank = self.train_x.shape[0], min(self.train_x.shape[0], self.rank)
        ids = np.arange(n) if rank == n else np.linspace(0, n - 1, rank, dtype=int)
        landmarks = self.train_x[ids]
        denom = 2 * bandwidth * bandwidth
        kmm = np.exp(-_sqdist(landmarks, landmarks) / denom)
        values, vectors = np.linalg.eigh(kmm)
        tolerance = (np.finfo(np.float64).eps * max(1, rank) *
                     max(1.0, float(np.max(np.abs(values)))))
        retained = values > tolerance
        policy = self.cfg.get("degeneracy_policy", "raise_explicit_error")
        _require(policy in {"raise_explicit_error",
                            "truncate_null_eigenspace"},
                 "unsupported degeneracy_policy")
        if policy == "raise_explicit_error":
            _require(np.all(retained),
                     "Nyström landmark kernel is singular")
        # Repeated source samples make the landmark Gram matrix singular while
        # contributing no additional kernel directions.  Under the explicit
        # truncation policy, use its Moore-Penrose inverse square root on the
        # numerically supported eigenspace; no jitter or random fallback is
        # introduced.
        _require(np.any(retained),
                 "Nyström landmark kernel has no positive eigenspace")
        knm = np.exp(-_sqdist(other, landmarks) / denom)
        return knm @ (vectors[:, retained] /
                      np.sqrt(values[retained])[None, :])

    def _features(self, other, bandwidth):
        pieces = []
        if self.use_linear:
            pieces.append(other / np.sqrt(float(other.shape[1])))
        if self.use_rbf:
            pieces.append(self._nystrom(other, bandwidth))
        return np.concatenate(pieces, axis=1)

    @staticmethod
    def _gcv(phi, target, ridges):
        pc = phi - np.mean(phi, axis=0, keepdims=True)
        tc = target - np.mean(target, axis=0, keepdims=True)
        u, singular, _ = np.linalg.svd(pc, full_matrices=False)
        projected, s2 = u.T @ tc, singular * singular
        result = []
        for ridge in ridges:
            leverage = s2 / (s2 + ridge)
            fitted = u @ (leverage[:, None] * projected)
            mse = float(np.mean((fitted - tc) ** 2))
            denom = (1 - float(np.sum(leverage)) / target.shape[0]) ** 2
            _require(np.isfinite(denom) and denom > _EPS,
                     "dual GCV denominator is degenerate")
            result.append(mse / denom)
        return result

    def predict(self, cls, patch):
        x = (self._visual(cls, patch) - self.mean) / self.scale
        embedding = ((self._features(x, self.bandwidth) - self.phi_mean) @
                     self.coef + self.offset)
        norm = np.linalg.norm(embedding, axis=1, keepdims=True)
        if bool(self.cfg.get("enable_degeneracy_errors", True)):
            _require(np.all(norm > _EPS),
                     "dual member produced a degenerate embedding")
        probs = _softmax((embedding / np.maximum(norm, _EPS)) @
                         self.anchors.T / self.temperature)
        entropy = -np.sum(probs * np.log(np.maximum(probs, _EPS)), axis=1)
        entropy /= np.log(self.scores.size)
        return probs @ self.scores, entropy


def _episodic_features(cls, patch, alpha):
    mean = np.mean(patch, axis=1)
    centered = patch - mean[:, None, :]
    dispersion = np.sqrt(np.mean(centered * centered, axis=1) + _EPS)
    neighbor = (np.mean(np.abs(np.diff(patch, axis=1)), axis=1)
                if patch.shape[1] > 1 else np.zeros_like(mean))
    energy = np.mean(centered * centered, axis=2)
    tail = centered[np.arange(cls.shape[0]), np.argmax(energy, axis=1)]
    global_token = alpha * cls + (1 - alpha) * mean
    return np.concatenate((global_token, dispersion, neighbor, tail), axis=1)


class _EpisodicMember:
    """Episodic token-statistics member, independent of kernel internals."""

    def __init__(self, cls, patch, mos, anchors, scores, cfg):
        self.cfg = cfg
        self.anchors = anchors / np.linalg.norm(anchors, axis=1, keepdims=True)
        self.scores = scores
        self.alpha = float(cfg.get("episodic_alpha_cls", cfg.get("alpha_cls", 0.6)))
        _require(0 <= self.alpha <= 1,
                 "episodic_alpha_cls must lie in [0, 1]")
        self.temperature = float(cfg.get("episodic_temperature",
                                         cfg.get("temperature", 0.25)))
        _require(np.isfinite(self.temperature) and self.temperature > 0,
                 "episodic temperature must be finite and positive")
        embedding_target = _anchor_targets(
            mos, anchors, scores, float(cfg.get(
                "episodic_anchor_bandwidth", cfg.get("anchor_bandwidth", 0.15))))
        self.score_scale = max(float(np.std(scores)), 0.1)
        target = np.concatenate((embedding_target,
                                 (mos / self.score_scale)[:, None]), axis=1)
        views = _DomainViews(cls, patch, cfg).source_domains(cls, patch)
        if not bool(cfg.get("enable_episodic_quality_consistency", True)):
            views = views[:1]
        raw = [_episodic_features(c, p, self.alpha) for _, c, p in views]
        self.mean = np.mean(raw[0], axis=0, keepdims=True)
        std = np.std(raw[0], axis=0, keepdims=True)
        self.scale = np.where(std > 1e-8, std, 1.0)
        standardized = [(value - self.mean) / self.scale for value in raw]
        self.nuisance = np.empty((standardized[0].shape[1], 0))
        use_head = bool(cfg.get("enable_episodic_distortion_head", True))
        use_orth = bool(cfg.get("enable_episodic_orthogonality", True))
        strength = float(cfg.get("episodic_orthogonality_strength", 0.1))
        _require(0 <= strength <= 1,
                 "episodic_orthogonality_strength must lie in [0, 1]")
        if use_head and use_orth and len(standardized) > 1 and strength > 0:
            delta = np.concatenate([value - standardized[0]
                                    for value in standardized[1:]], axis=0)
            codes = np.repeat(np.eye(len(standardized) - 1), mos.size, axis=0)
            head, _ = _ridge(delta, codes, float(cfg.get(
                "episodic_distortion_ridge", 0.5)))
            u, singular, _ = np.linalg.svd(head, full_matrices=False)
            keep = (singular > max(singular[0] * 1e-8, _EPS)
                    if singular.size else np.zeros(0, dtype=bool))
            self.nuisance = u[:, keep] * np.sqrt(strength)
        transformed = [self._quality_space(value) for value in standardized]
        x, y = np.concatenate(transformed), np.tile(target, (len(transformed), 1))
        domain_weight = np.full(len(transformed), 1 / len(transformed))
        use_dro = (bool(cfg.get("enable_episodic_group_dro", True)) and
                   len(transformed) > 1)
        rounds = max(1, int(cfg.get("episodic_group_dro_rounds", 4))) if use_dro else 1
        ridge = float(cfg.get("episodic_ridge", 0.12))
        for _ in range(rounds):
            weights = np.concatenate([
                np.full(mos.size, domain_weight[i] / mos.size)
                for i in range(len(transformed))])
            self.coef, self.bias = _ridge(x, y, ridge, weights)
            if use_dro:
                loss = np.asarray([np.mean((value @ self.coef + self.bias - target) ** 2)
                                   for value in transformed])
                relative = loss / max(float(np.mean(loss)), _EPS)
                eta = float(cfg.get("episodic_group_dro_eta", 0.35))
                domain_weight *= np.exp(np.clip(eta * relative, -20, 20))
                domain_weight /= np.sum(domain_weight)
        self.blend = float(cfg.get("episodic_direct_quality_blend", 0.65))
        _require(0 <= self.blend <= 1,
                 "episodic_direct_quality_blend must lie in [0, 1]")
        self.use_anchor = bool(cfg.get("enable_episodic_anchor_decoder", True))
        self.use_direct = bool(cfg.get("enable_episodic_direct_decoder", True))
        _require(self.use_anchor or self.use_direct,
                 "episodic member requires at least one decoder")

    def _quality_space(self, x):
        if self.nuisance.shape[1] == 0:
            return x
        return x - (x @ self.nuisance) @ self.nuisance.T

    def predict(self, cls, patch):
        raw = _episodic_features(cls, patch, self.alpha)
        projected = self._quality_space((raw - self.mean) / self.scale) @ self.coef + self.bias
        direct = projected[:, -1] * self.score_scale
        embedding = projected[:, :-1]
        norm = np.linalg.norm(embedding, axis=1, keepdims=True)
        if self.use_anchor and bool(self.cfg.get("enable_degeneracy_errors", True)):
            _require(np.all(norm > _EPS),
                     "episodic member produced a degenerate embedding")
        if self.use_anchor:
            probs = _softmax((embedding / np.maximum(norm, _EPS)) @
                             self.anchors.T / self.temperature)
            anchor = probs @ self.scores
            entropy = -np.sum(probs * np.log(np.maximum(probs, _EPS)), axis=1)
            entropy /= np.log(self.scores.size)
        else:
            anchor, entropy = direct, np.zeros_like(direct)
        if self.use_anchor and self.use_direct:
            score = self.blend * direct + (1 - self.blend) * anchor
        elif self.use_direct:
            score = direct
        else:
            score = anchor
        return score, entropy


def _member_names(cfg):
    requested = tuple(cfg.get("members", (_DUAL, _EPISODIC)))
    unknown = set(requested) - {_DUAL, _EPISODIC}
    _require(not unknown, "unknown ensemble members: %s" % sorted(unknown))
    active = []
    if _DUAL in requested and bool(cfg.get(
            "enable_standardized_dual_kernel_rali", True)):
        active.append(_DUAL)
    if _EPISODIC in requested and bool(cfg.get(
            "enable_episodic_token_domain_generalization", True)):
        active.append(_EPISODIC)
    _require(active, "at least one ensemble member must be enabled")
    return active


def _fit_member(name, cls, patch, mos, anchors, scores, cfg):
    if name == _DUAL:
        return _DualKernelMember(cls, patch, mos, anchors, scores, cfg)
    if name == _EPISODIC:
        return _EpisodicMember(cls, patch, mos, anchors, scores, cfg)
    raise ValueError("unknown member %r" % name)


def _blend(pred, entropy, view_var, weights, beta_v, beta_e, simplex):
    if pred.shape[-1] == 1:
        return pred[..., 0]
    if simplex:
        confidence = np.broadcast_to(weights, pred.shape).copy()
        if beta_v > 0:
            confidence *= np.exp(-beta_v * view_var)
        if beta_e > 0:
            confidence *= np.exp(-beta_e * entropy)
        total = np.sum(confidence, axis=-1, keepdims=True)
        _require(np.all(total > _EPS), "adaptive convex weights are degenerate")
        return np.sum((confidence / total) * pred, axis=-1)
    return np.sum(pred * weights, axis=-1)


def _fit_stacker(oof_pred, oof_entropy, mos, cfg):
    domains, _, members = oof_pred.shape
    variance_scale = max(float(np.var(mos)), 1e-8)
    if members == 1 or not bool(cfg.get("enable_cross_fitted_stacking", True)):
        return {"weights": np.full(members, 1 / members),
                "beta_variance": 0.0, "beta_entropy": 0.0,
                "variance_scale": variance_scale, "simplex": True}
    simplex = bool(cfg.get("enable_simplex_weight_constraints", True))
    if simplex:
        _require(cfg.get("weight_constraints", "nonnegative_sum_to_one") ==
                 "nonnegative_sum_to_one", "unsupported active weight_constraints")
    feature_names = set(cfg.get(
        "stacking_features",
        ("member_prediction", "member_view_variance", "anchor_entropy")))
    unknown = feature_names - {
        "member_prediction", "member_view_variance", "anchor_entropy"}
    _require(not unknown, "unknown stacking_features: %s" % sorted(unknown))
    use_prediction = bool(cfg.get(
        "enable_member_prediction_feature", "member_prediction" in feature_names))
    use_variance = bool(cfg.get(
        "enable_member_view_variance_feature",
        "member_view_variance" in feature_names))
    use_entropy = bool(cfg.get(
        "enable_anchor_entropy_feature", "anchor_entropy" in feature_names))
    view_var = np.var(oof_pred, axis=0) / variance_scale
    if use_prediction and "stacking_weight_grid" in cfg:
        alphas = [float(v) for v in cfg["stacking_weight_grid"]]
    elif use_prediction:
        alphas = list(np.linspace(0, 1, 41) if simplex else
                      np.linspace(-0.5, 1.5, 81))
    else:
        alphas = [0.5]
    if simplex and not bool(cfg.get("member_vertices_in_search",
                                    cfg.get("enable_member_vertices", True))):
        alphas = [v for v in alphas if 0 < v < 1]
    _require(alphas and all(np.isfinite(v) for v in alphas),
             "stacking weight search has no valid candidates")
    if simplex:
        _require(all(0 <= v <= 1 for v in alphas),
                 "simplex stacking weights must lie in [0, 1]")
    beta_v = ([float(v) for v in cfg.get(
        "stacking_variance_grid", (0.0, 0.5, 1.0, 2.0))]
        if use_variance and simplex else [0.0])
    beta_e = ([float(v) for v in cfg.get(
        "stacking_entropy_grid", (0.0, 0.5, 1.0))]
        if use_entropy and simplex else [0.0])
    _require(all(np.isfinite(v) and v >= 0 for v in beta_v + beta_e),
             "stacking uncertainty grids must be finite and nonnegative")
    objective_name = cfg.get(
        "selection_objective",
        "mean_mse_plus_0.5_worst_pseudo_domain_mse")
    _require(objective_name in {
        "mean_mse_plus_0.5_worst_pseudo_domain_mse", "mean_mse", "clean_mse"},
        "unsupported selection_objective")
    robust = bool(cfg.get(
        "enable_robust_pseudo_domain_objective",
        objective_name == "mean_mse_plus_0.5_worst_pseudo_domain_mse"))
    penalty = float(cfg.get("worst_pseudo_domain_weight", 0.5))
    _require(np.isfinite(penalty) and penalty >= 0,
             "worst_pseudo_domain_weight must be nonnegative")
    best = None
    broadcast_var = np.broadcast_to(view_var[None, :, :], oof_pred.shape)
    for alpha in alphas:
        weights = np.asarray([alpha, 1 - alpha])
        for bv in beta_v:
            for be in beta_e:
                prediction = _blend(oof_pred, oof_entropy, broadcast_var,
                                    weights, bv, be, simplex)
                mse = np.mean((prediction - mos[None, :]) ** 2, axis=1)
                objective = (float(mse[0]) if objective_name == "clean_mse"
                             else float(np.mean(mse)))
                if robust and domains > 1:
                    objective += penalty * float(np.max(mse[1:]))
                key = (objective, abs(alpha - 0.5), bv + be, alpha, bv, be)
                if best is None or key < best[0]:
                    best = (key, weights.copy(), bv, be)
    return {"weights": best[1], "beta_variance": best[2],
            "beta_entropy": best[3], "variance_scale": variance_scale,
            "simplex": simplex}


def _source_stacker(cls, patch, mos, anchors, scores, names, cfg):
    n = mos.size
    cross_fit = bool(cfg.get("enable_cross_fitted_stacking", True)) and len(names) > 1
    if not cross_fit:
        dummy = np.zeros((1, n, len(names)))
        return _fit_stacker(dummy, dummy, mos, cfg)
    _require(n >= 3, "cross-fitted stacking requires at least three source samples")
    selection_name = cfg.get("weight_selection", "nested_source_oof")
    _require(selection_name in {"nested_source_oof", "source_in_sample"},
             "unsupported weight_selection")
    nested = bool(cfg.get("enable_nested_source_oof",
                          selection_name == "nested_source_oof"))
    if nested:
        folds = min(max(2, int(cfg.get("source_oof_folds", 5))), n)
        fold_id = np.empty(n, dtype=int)
        order = np.argsort(mos, kind="mergesort")
        fold_id[order] = np.arange(n) % folds
        split = [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f))
                 for f in range(folds)]
    else:
        split = [(np.arange(n), np.arange(n))]
    domains = ["clean"] + _active_domains(cfg)
    pred = np.empty((len(domains), n, len(names)))
    entropy = np.empty_like(pred)
    for train_ids, valid_ids in split:
        _require(train_ids.size >= 2,
                 "each source OOF training fold needs at least two samples")
        transformer = _DomainViews(cls[train_ids], patch[train_ids], cfg)
        views = transformer.source_domains(cls[valid_ids], patch[valid_ids])
        _require([item[0] for item in views] == domains,
                 "pseudo-domain plan changed across source folds")
        for member_index, name in enumerate(names):
            model = _fit_member(name, cls[train_ids], patch[train_ids],
                                mos[train_ids], anchors, scores, cfg)
            for domain_index, (_, vc, vp) in enumerate(views):
                p, e = model.predict(vc, vp)
                pred[domain_index, valid_ids, member_index] = p
                entropy[domain_index, valid_ids, member_index] = e
    if bool(cfg.get("finite_checks", True)):
        _require(np.all(np.isfinite(pred)) and np.all(np.isfinite(entropy)),
                 "source OOF member statistics are non-finite")
    return _fit_stacker(pred, entropy, mos, cfg)


def run_rali_iqa(bundle, config=None):
    """Fit strictly on ``bundle['train']`` and score every evaluation split."""
    cfg = dict(config or {})
    _require(cfg.get("method", "cross_fitted_robust_convex_ensemble") ==
             "cross_fitted_robust_convex_ensemble", "unsupported method")
    _require(cfg.get("degeneracy_policy", "raise_explicit_error") in
             {"raise_explicit_error", "truncate_null_eigenspace"},
             "unsupported degeneracy_policy")
    finite = bool(cfg.get("finite_checks", True))
    anchors, scores, tc, tp, mos, datasets = _validate(bundle, finite)
    names = _member_names(cfg)
    stacker = _source_stacker(tc, tp, mos, anchors, scores, names, cfg)
    members = [_fit_member(name, tc, tp, mos, anchors, scores, cfg)
               for name in names]
    transformer = _DomainViews(tc, tp, cfg)
    test_time = cfg.get("test_time", "frozen_deterministic_multi_view_consensus")
    _require(test_time in {"frozen_deterministic_multi_view_consensus",
                           "single_view", "none", False},
             "unsupported test_time mode")
    multi_view = bool(cfg.get(
        "enable_multi_view_consensus",
        test_time == "frozen_deterministic_multi_view_consensus"))
    if test_time in ("single_view", "none", False):
        multi_view = False
    count = max(1, int(cfg.get("consensus_views", 4))) if multi_view else 1
    uncertainty_name = cfg.get(
        "uncertainty", "member_disagreement_plus_view_variance")
    _require(uncertainty_name in {
        "member_disagreement_plus_view_variance", "member_disagreement",
        "view_variance", "none", False}, "unsupported uncertainty mode")
    uncertainty = bool(cfg.get("enable_uncertainty",
                               uncertainty_name not in ("none", False)))
    use_disagreement = bool(cfg.get(
        "enable_member_disagreement_uncertainty",
        uncertainty_name in ("member_disagreement_plus_view_variance",
                             "member_disagreement")))
    use_view_variance = bool(cfg.get(
        "enable_view_variance_uncertainty",
        uncertainty_name in ("member_disagreement_plus_view_variance",
                             "view_variance")))
    answer = {}
    for name, (ec, ep) in datasets.items():
        if ec.shape[0] == 0:
            answer[name] = {"quality_scores": np.empty(0, dtype=np.float64)}
            continue
        views = transformer.inference_views(ec, ep, count)
        pred = np.empty((len(views), ec.shape[0], len(members)))
        entropy = np.empty_like(pred)
        for view_index, (_, vc, vp) in enumerate(views):
            for member_index, member in enumerate(members):
                p, e = member.predict(vc, vp)
                pred[view_index, :, member_index] = p
                entropy[view_index, :, member_index] = e
        member_view_var = np.var(pred, axis=0) / stacker["variance_scale"]
        stacked = _blend(
            pred, entropy,
            np.broadcast_to(member_view_var[None, :, :], pred.shape),
            stacker["weights"], stacker["beta_variance"],
            stacker["beta_entropy"], stacker["simplex"])
        if stacked.shape[0] == 1:
            quality = stacked[0]
        elif uncertainty:
            center = np.mean(stacked, axis=0, keepdims=True)
            log_confidence = np.zeros_like(stacked)
            if use_view_variance:
                log_confidence -= ((stacked - center) ** 2) / \
                                  stacker["variance_scale"]
            if use_disagreement and pred.shape[2] > 1:
                disagreement = (np.var(pred, axis=2) /
                                stacker["variance_scale"])
                log_confidence -= disagreement
            _require(np.all(np.isfinite(log_confidence)),
                     "test-time consensus log confidence is non-finite")
            # Normalize in log space.  Directly multiplying exp(-penalty)
            # underflows when every view has a large (but finite) penalty,
            # even though their relative confidences remain well-defined.
            log_confidence -= np.max(log_confidence, axis=0, keepdims=True)
            confidence = np.exp(log_confidence)
            total = np.sum(confidence, axis=0)
            _require(np.all(np.isfinite(total)) and np.all(total > 0.0),
                     "test-time consensus confidence is degenerate")
            quality = np.sum(confidence * stacked, axis=0) / total
        else:
            quality = np.mean(stacked, axis=0)
        if finite and not np.all(np.isfinite(quality)):
            raise FloatingPointError(
                "evaluation dataset %r produced non-finite scores" % name)
        answer[name] = {"quality_scores": quality.astype(np.float64, copy=False)}
    return answer
