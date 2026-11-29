"""Bias-centred robust monotone temporal sparse autoencoder.

The implementation deliberately keeps every proposed mechanism switchable through
``config``. All optimisation is deterministic and uses only NumPy.
"""

import numpy as np


_EPS = 1e-12


def _enabled(
    cfg, toggle, descriptor, active_value, default=True, aliases=()
):
    """Resolve an explicit boolean toggle, then its descriptive config field."""
    for name in (toggle,) + tuple(aliases):
        if name in cfg:
            value = cfg[name]
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean")
            return bool(value)
    value = cfg.get(descriptor, active_value if default else None)
    if isinstance(value, bool):
        return value
    return value == active_value if value is not None else default


def _project_dictionary(D):
    """Project columns onto the unit Euclidean ball."""
    D = np.asarray(D, dtype=np.float64).copy()
    norms = np.linalg.norm(D, axis=0)
    D /= np.maximum(1.0, norms)[None, :]
    return D


def _mad_delta(sequences, offset, D, cfg):
    """MAD calibration from initial model residuals, using training data only."""
    d = offset.size
    nonempty = []
    for X in sequences:
        if not X.shape[0]:
            continue
        centered = X - offset[None, :]
        initial = np.maximum(0.0, centered @ D) * 0.25
        nonempty.append(centered - initial @ D.T)
    if not nonempty:
        return np.ones(d, dtype=np.float64)
    values = np.concatenate(nonempty, axis=0).ravel()
    median = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - median)))
    floor = float(cfg.get("huber_delta_floor", 1e-6))
    multiplier = float(
        cfg.get("huber_delta_multiplier", cfg.get("huber_delta_scale", 1.345))
    )
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("huber_delta_floor must be positive and finite")
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("huber_delta_multiplier must be positive and finite")
    if sigma <= floor:
        sigma = float(np.median(np.abs(values)))
    return np.full(d, max(floor, multiplier * sigma), dtype=np.float64)


def _rho_and_psi(residual, delta, robust):
    """Return elementwise loss and derivative with respect to residual."""
    if not robust:
        return 0.5 * residual * residual, residual
    scale = delta[None, :]
    radius = np.hypot(scale, residual)
    return scale * (radius - scale), scale * residual / np.maximum(radius, _EPS)


def _smooth_code_value_grad(Xc, Z, D, delta, gamma, robust):
    residual = Xc - Z @ D.T
    losses, psi = _rho_and_psi(residual, delta, robust)
    value = float(np.sum(losses))
    grad = -psi @ D
    if gamma > 0.0 and Z.shape[0] > 1:
        diff = Z[1:] - Z[:-1]
        value += 0.5 * gamma * float(np.sum(diff * diff))
        grad[:-1] -= gamma * diff
        grad[1:] += gamma * diff
    return value, grad


def _code_objective(Xc, Z, D, delta, lam, gamma, robust):
    smooth, _ = _smooth_code_value_grad(Xc, Z, D, delta, gamma, robust)
    return smooth + lam * float(np.sum(Z))


def _kkt_residual(grad, Z, lam):
    stationarity = grad + lam
    violation = np.where(
        Z > 1e-10, np.abs(stationarity), np.maximum(-stationarity, 0.0)
    )
    return float(np.max(violation)) if violation.size else 0.0


def _encode_monotone(
    Xc,
    D,
    delta,
    lam,
    gamma,
    max_iterations,
    rel_tol,
    kkt_tol,
    robust,
    use_fista,
    use_backtracking,
    use_spectral_step,
    use_monotone,
    use_relative_stop,
    use_kkt_stop,
    Z0=None,
):
    """Nonnegative proximal solver with monotone FISTA and backtracking."""
    T, m = Xc.shape[0], D.shape[1]
    if T == 0:
        return np.zeros((0, m), dtype=np.float64)
    if Z0 is None or Z0.shape != (T, m):
        Z = np.zeros((T, m), dtype=np.float64)
    else:
        Z = np.maximum(0.0, np.asarray(Z0, dtype=np.float64).copy())

    if use_spectral_step:
        spectral = float(np.linalg.norm(D, ord=2) ** 2)
    else:
        spectral = float(np.sum(D * D))
    L = max(_EPS, spectral + 4.0 * max(0.0, gamma))
    step = 1.0 / L
    Y = Z.copy()
    momentum = 1.0
    obj = _code_objective(Xc, Z, D, delta, lam, gamma, robust)

    for _ in range(max_iterations):
        smooth_y, grad_y = _smooth_code_value_grad(
            Xc, Y, D, delta, gamma, robust
        )
        trial_step = step
        accepted = False
        for _bt in range(32 if use_backtracking else 1):
            candidate = np.maximum(0.0, Y - trial_step * (grad_y + lam))
            if not use_backtracking:
                accepted = True
                break
            diff = candidate - Y
            smooth_c, _ = _smooth_code_value_grad(
                Xc, candidate, D, delta, gamma, robust
            )
            majorizer = (
                smooth_y
                + float(np.sum(grad_y * diff))
                + float(np.sum(diff * diff)) / (2.0 * trial_step)
            )
            if smooth_c <= majorizer + 1e-11 * max(1.0, abs(smooth_y)):
                accepted = True
                break
            trial_step *= 0.5
        if not accepted:
            candidate = np.maximum(0.0, Y - trial_step * (grad_y + lam))

        candidate_obj = _code_objective(
            Xc, candidate, D, delta, lam, gamma, robust
        )
        if use_monotone and candidate_obj > obj + 1e-12 * max(1.0, abs(obj)):
            Y = Z.copy()
            momentum = 1.0
            _, grad_y = _smooth_code_value_grad(
                Xc, Y, D, delta, gamma, robust
            )
            trial_step = min(step, 1.0 / L)
            for _bt in range(40):
                candidate = np.maximum(0.0, Y - trial_step * (grad_y + lam))
                candidate_obj = _code_objective(
                    Xc, candidate, D, delta, lam, gamma, robust
                )
                if candidate_obj <= obj + 1e-12 * max(1.0, abs(obj)):
                    break
                trial_step *= 0.5

        old_obj = obj
        old_Z = Z
        Z = candidate
        obj = candidate_obj
        _, grad_z = _smooth_code_value_grad(Xc, Z, D, delta, gamma, robust)
        rel_change = abs(old_obj - obj) / max(1.0, abs(old_obj))
        stopping_tests = []
        if use_relative_stop:
            stopping_tests.append(rel_change <= rel_tol)
        if use_kkt_stop:
            stopping_tests.append(_kkt_residual(grad_z, Z, lam) <= kkt_tol)
        if stopping_tests and all(stopping_tests):
            break

        if use_fista:
            next_momentum = 0.5 * (
                1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)
            )
            Y = Z + ((momentum - 1.0) / next_momentum) * (Z - old_Z)
            momentum = next_momentum
        else:
            Y = Z.copy()
            momentum = 1.0
        step = min(1.0 / _EPS, trial_step * (1.25 if use_backtracking else 1.0))
    return Z


def _data_objective(sequences, codes, D, offset, delta, robust):
    total = 0.0
    for X, Z in zip(sequences, codes):
        residual = X - offset[None, :] - Z @ D.T
        losses, _ = _rho_and_psi(residual, delta, robust)
        total += float(np.sum(losses))
    return total


def _full_objective(sequences, codes, D, offset, delta, lam, gamma, robust):
    total = _data_objective(sequences, codes, D, offset, delta, robust)
    for Z in codes:
        total += lam * float(np.sum(Z))
        if gamma > 0.0 and Z.shape[0] > 1:
            diff = Z[1:] - Z[:-1]
            total += 0.5 * gamma * float(np.sum(diff * diff))
    return total


def _robust_location(values, start, delta, tolerance, max_iterations):
    """Safeguarded bracketed Newton solve for one pseudo-Huber location."""
    if values.size == 0:
        return float(start)
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo <= tolerance:
        return 0.5 * (lo + hi)
    x = float(np.clip(start, lo, hi))
    for _ in range(max_iterations):
        difference = x - values
        radius = np.hypot(delta, difference)
        g = float(np.sum(delta * difference / np.maximum(radius, _EPS)))
        if g > 0.0:
            hi = x
        else:
            lo = x
        if hi - lo <= tolerance * max(1.0, abs(x)):
            break
        h = float(np.sum((delta / np.maximum(radius, _EPS)) ** 3))
        proposal = x - g / max(h, _EPS)
        if not np.isfinite(proposal) or proposal <= lo or proposal >= hi:
            proposal = 0.5 * (lo + hi)
        x = proposal
    return float(np.clip(x, lo, hi))


def _update_bias(sequences, codes, D, offset, delta, robust, cfg):
    nonempty = [
        X - Z @ D.T for X, Z in zip(sequences, codes) if X.shape[0]
    ]
    if not nonempty:
        return offset.copy()
    targets = np.concatenate(nonempty, axis=0)
    proposed = offset.copy()
    if robust:
        tol = max(_EPS, float(cfg.get("bias_update_tolerance", 1e-7)))
        bias_iters = max(1, int(cfg.get("bias_max_iterations", 80)))
        for j in range(offset.size):
            proposed[j] = _robust_location(
                targets[:, j], offset[j], delta[j], tol, bias_iters
            )
    else:
        proposed = np.mean(targets, axis=0)

    before = _data_objective(sequences, codes, D, offset, delta, robust)
    after = _data_objective(sequences, codes, D, proposed, delta, robust)
    if after <= before + 1e-12 * max(1.0, abs(before)):
        return proposed
    return offset.copy()


def _update_dictionary(
    sequences, codes, D, offset, delta, robust, cfg,
    use_line_search, use_projection,
):
    """One line-searched projected block-coordinate sweep."""
    if not sequences:
        return D
    result = D.copy()
    shrink = float(cfg.get("dictionary_line_search_shrink", 0.5))
    shrink = min(0.9, max(0.1, shrink))
    initial_rate = float(cfg.get("dict_lr", 0.30))
    if not np.isfinite(initial_rate) or initial_rate < 0.0:
        raise ValueError("dict_lr must be finite and nonnegative")
    max_backtracks = max(
        1, int(cfg.get("dictionary_backtracking_steps", 24))
    )
    for k in range(result.shape[1]):
        gradient = np.zeros(result.shape[0], dtype=np.float64)
        curvature = np.zeros(result.shape[0], dtype=np.float64)
        active = False
        for X, Z in zip(sequences, codes):
            z = Z[:, k]
            if z.size == 0 or float(z @ z) <= _EPS:
                continue
            active = True
            residual = X - offset[None, :] - Z @ result.T
            _, psi = _rho_and_psi(residual, delta, robust)
            gradient -= psi.T @ z
            if robust:
                radius = np.hypot(delta[None, :], residual)
                weights = (delta[None, :] / np.maximum(radius, _EPS)) ** 3
                curvature += (weights * (z[:, None] ** 2)).sum(axis=0)
            else:
                curvature += float(z @ z)
        if not active:
            continue
        direction = -gradient / np.maximum(curvature, 1e-8)
        before = _data_objective(
            sequences, codes, result, offset, delta, robust
        )
        old_column = result[:, k].copy()
        alpha = initial_rate
        for _ in range(max_backtracks if use_line_search else 1):
            trial_column = old_column + alpha * direction
            norm = float(np.linalg.norm(trial_column))
            if use_projection and norm > 1.0:
                trial_column /= norm
            result[:, k] = trial_column
            after = _data_objective(
                sequences, codes, result, offset, delta, robust
            )
            if (not use_line_search) or after <= before + 1e-12 * max(1.0, abs(before)):
                break
            result[:, k] = old_column
            alpha *= shrink
        else:
            result[:, k] = old_column
    return result


def run_tsae(bundle, config=None):
    """Fit the dictionary and encode evaluation sequences.

    Principal ablation toggles are ``use_robust_loss``,
    ``use_decoder_bias``, ``center_inputs``, ``use_l1_codes``,
    ``use_temporal_penalty``, ``use_fista``, ``use_backtracking``,
    ``use_bias_newton``, and ``use_dictionary_update``.
    """
    cfg = {} if config is None else dict(config)
    robust = _enabled(
        cfg,
        "use_robust_loss",
        "reconstruction_loss",
        "pseudo_huber",
        aliases=("robust_loss_enabled",),
    )
    use_bias = _enabled(
        cfg,
        "use_decoder_bias",
        "decoder_bias",
        "trainable_robust_location",
        aliases=("decoder_bias_enabled",),
    )
    center_inputs = _enabled(
        cfg,
        "center_inputs",
        "input_centering",
        "coordinatewise_median",
        aliases=("center_inputs_enabled",),
    )
    use_l1 = _enabled(
        cfg,
        "use_l1_codes",
        "latent_codes",
        "nonnegative_l1",
        aliases=("l1_penalty_enabled",),
    )
    use_temporal = _enabled(
        cfg,
        "use_temporal_penalty",
        "temporal_penalty",
        "baseline_quadratic",
        aliases=("temporal_smoothness_enabled",),
    )
    use_fista = _enabled(
        cfg,
        "use_fista",
        "code_solver",
        "monotone_fista_with_backtracking",
        aliases=("fista_acceleration_enabled",),
    )
    use_backtracking = _enabled(
        cfg,
        "use_backtracking",
        "backtracking",
        "enabled",
        default=use_fista,
        aliases=("backtracking_enabled",),
    )
    use_bias_newton = _enabled(
        cfg,
        "use_bias_newton",
        "decoder_bias_update",
        "bracketed_newton_pseudo_huber_location",
        aliases=("bias_update_enabled", "bias_newton_enabled"),
    )
    use_dictionary_update = _enabled(
        cfg,
        "use_dictionary_update",
        "dictionary_update",
        "line_searched_projected_block_coordinate",
        aliases=("dictionary_update_enabled",),
    )
    use_mad = _enabled(
        cfg,
        "use_mad_calibration",
        "huber_delta",
        "mad_calibrated",
        aliases=("mad_calibration_enabled",),
    )
    use_spectral_step = _enabled(
        cfg,
        "use_spectral_initial_step",
        "initial_step",
        "spectral_bound",
        aliases=("spectral_initial_step_enabled",),
    )
    use_monotone = _enabled(
        cfg,
        "use_monotone_acceptance",
        "acceptance_rule",
        "full_objective_monotone",
        aliases=("monotone_objective_enabled",),
    )
    use_relative_stop = _enabled(
        cfg,
        "use_relative_objective_stopping",
        "relative_objective_stopping",
        "enabled",
        aliases=("relative_objective_stopping_enabled",),
    )
    use_kkt_stop = _enabled(
        cfg,
        "use_kkt_stopping",
        "kkt_stopping",
        "enabled",
        aliases=("kkt_stopping_enabled",),
    )
    use_dictionary_line_search = _enabled(
        cfg,
        "use_dictionary_line_search",
        "dictionary_line_search",
        "enabled",
        aliases=("dictionary_line_search_enabled",),
    )
    use_dictionary_projection = _enabled(
        cfg,
        "use_dictionary_projection",
        "dictionary_projection",
        "unit_ball",
        aliases=("dictionary_projection_enabled",),
    )
    use_matched_tolerance = _enabled(
        cfg,
        "use_matched_encoding_tolerance",
        "train_eval_encoding_tolerance",
        "identical",
        aliases=("matched_encoding_tolerance_enabled",),
    )
    use_median_bias_initialization = _enabled(
        cfg,
        "use_median_bias_initialization",
        "decoder_bias_initialization",
        "coordinatewise_median",
        aliases=("median_bias_initialization_enabled",),
    )

    raw_lam = float(cfg.get("l1_penalty", 0.12))
    raw_gamma = float(cfg.get("temporal_smoothness", 0.12))
    if not np.isfinite(raw_lam) or raw_lam < 0.0:
        raise ValueError("l1_penalty must be finite and nonnegative")
    if not np.isfinite(raw_gamma) or raw_gamma < 0.0:
        raise ValueError("temporal_smoothness must be finite and nonnegative")
    lam = raw_lam if use_l1 else 0.0
    gamma = raw_gamma if use_temporal else 0.0
    max_iterations = max(
        1, int(cfg.get("max_iterations", cfg.get("ista_iterations", 300)))
    )
    rel_tol = max(
        0.0, float(cfg.get("relative_objective_tolerance", 1e-6))
    )
    kkt_tol = max(0.0, float(cfg.get("kkt_tolerance", 1e-5)))
    dictionary_passes = max(
        0, int(cfg.get("dictionary_passes", cfg.get("dict_steps", 4)))
    )

    d_in = int(bundle["d_in"])
    m_dict = int(bundle["m_dict"])
    D = np.asarray(bundle["D_init"], dtype=np.float64).copy()
    if D.shape != (d_in, m_dict):
        raise ValueError("D_init shape does not match (d_in, m_dict)")
    if not np.all(np.isfinite(D)):
        raise ValueError("D_init must contain only finite values")
    if use_dictionary_projection:
        D = _project_dictionary(D)

    train = [
        np.asarray(x, dtype=np.float64) for x in bundle["train_sequences"]
    ]
    eval_sequences = [
        np.asarray(x, dtype=np.float64) for x in bundle["eval_sequences"]
    ]
    for X in train + eval_sequences:
        if X.ndim != 2 or X.shape[1] != d_in:
            raise ValueError("each sequence must have shape (T, d_in)")
        if not np.all(np.isfinite(X)):
            raise ValueError("sequences must contain only finite values")

    nonempty_train = [x for x in train if x.shape[0]]
    if center_inputs and use_median_bias_initialization and nonempty_train:
        offset = np.median(np.concatenate(nonempty_train, axis=0), axis=0)
    else:
        offset = np.zeros(d_in, dtype=np.float64)
    if (
        use_bias
        and use_median_bias_initialization
        and (not center_inputs)
        and nonempty_train
    ):
        offset = np.median(np.concatenate(nonempty_train, axis=0), axis=0)
    if not use_bias and not center_inputs:
        offset.fill(0.0)

    delta_setting = cfg.get("huber_delta", "mad_calibrated")
    if robust and delta_setting == "mad_calibrated":
        delta = (
            _mad_delta(train, offset, D, cfg)
            if use_mad
            else np.ones(d_in, dtype=np.float64)
        )
    else:
        raw_delta = 1.0 if delta_setting == "mad_calibrated" else delta_setting
        try:
            delta = np.broadcast_to(
                np.asarray(raw_delta, dtype=np.float64), (d_in,)
            ).copy()
        except (TypeError, ValueError) as exc:
            raise ValueError("huber_delta must be numeric or mad_calibrated") from exc
        if not np.all(np.isfinite(delta)) or np.any(delta <= 0.0):
            raise ValueError("huber_delta must be positive and finite")

    codes = [
        np.zeros((X.shape[0], m_dict), dtype=np.float64) for X in train
    ]
    for _ in range(dictionary_passes):
        old_D, old_offset = D.copy(), offset.copy()
        old_codes = [z.copy() for z in codes]
        old_obj = _full_objective(
            train, codes, D, offset, delta, lam, gamma, robust
        )

        for i, X in enumerate(train):
            train_iterations = (
                max_iterations if use_matched_tolerance else max(6, max_iterations // 2)
            )
            codes[i] = _encode_monotone(
                X - offset[None, :],
                D,
                delta,
                lam,
                gamma,
                train_iterations,
                rel_tol,
                kkt_tol,
                robust,
                use_fista,
                use_backtracking,
                use_spectral_step,
                use_monotone,
                use_relative_stop,
                use_kkt_stop,
                codes[i],
            )
        if use_bias and use_bias_newton:
            offset = _update_bias(
                train, codes, D, offset, delta, robust, cfg
            )
        if use_dictionary_update:
            D = _update_dictionary(
                train,
                codes,
                D,
                offset,
                delta,
                robust,
                cfg,
                use_dictionary_line_search,
                use_dictionary_projection,
            )

        new_obj = _full_objective(
            train, codes, D, offset, delta, lam, gamma, robust
        )
        if use_monotone and new_obj > old_obj + 1e-10 * max(1.0, abs(old_obj)):
            D, offset, codes = old_D, old_offset, old_codes

    reconstructions = []
    latents = []
    for X in eval_sequences:
        Z = _encode_monotone(
            X - offset[None, :],
            D,
            delta,
            lam,
            gamma,
            max_iterations,
            rel_tol,
            kkt_tol,
            robust,
            use_fista,
            use_backtracking,
            use_spectral_step,
            use_monotone,
            use_relative_stop,
            use_kkt_stop,
        )
        reconstruction = offset[None, :] + Z @ D.T
        if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(reconstruction)):
            raise FloatingPointError("solver produced nonfinite output")
        reconstructions.append(np.asarray(reconstruction, dtype=np.float64))
        latents.append(np.asarray(Z, dtype=np.float64))

    return {
        "D_est": D,
        "reconstructions": reconstructions,
        "latents": latents,
    }
