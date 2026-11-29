"""Interval-curvature certified lifted Douglas--Rachford solver."""

import numpy as np


_FACTOR_CACHE = {}


def _cached_projection_factors(M, d):
    """Factors for projection onto ``M y = b, y = s``."""
    key = (id(M), d)
    cached = _FACTOR_CACHE.get(key)
    if cached is not None and cached[0] is M:
        return cached[1], cached[2]
    A = np.block([[M, np.zeros_like(M)], [np.eye(d), -np.eye(d)]])
    AAT_inv_AT = np.linalg.solve(A @ A.T, A).T
    _FACTOR_CACHE[key] = (M, A, AAT_inv_AT)
    return A, AAT_inv_AT


def _validate_inputs(Q, q, M, b, lower, upper, alpha, check_shapes, check_finite):
    d = q.size
    if check_shapes:
        if q.ndim != 1 or lower.shape != (d,) or upper.shape != (d,):
            raise ValueError("q, lower, and upper must be one-dimensional d-vectors")
        if Q.shape != (d, d):
            raise ValueError("Q must have shape (d, d)")
        if M.ndim != 2 or M.shape[1] != d or b.shape != (M.shape[0],):
            raise ValueError("M and b must have shapes (m, d) and (m,)")
        if np.any(lower > upper):
            raise ValueError("lower must not exceed upper")
    if check_finite:
        arrays = (Q, q, M, b, lower, upper)
        if not np.isfinite(alpha) or any(not np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("problem data must be finite")


def _sine_interval_extrema(lower, upper):
    """Return the exact componentwise min/max of sine on closed intervals."""
    sin_lower = np.sin(lower)
    sin_upper = np.sin(upper)
    sin_min = np.minimum(sin_lower, sin_upper)
    sin_max = np.maximum(sin_lower, sin_upper)

    full_period = (upper - lower) >= 2.0 * np.pi
    # A maximum occurs at pi/2 + 2 k pi and a minimum at -pi/2 + 2 k pi.
    max_k_lo = np.ceil((lower - 0.5 * np.pi) / (2.0 * np.pi))
    max_k_hi = np.floor((upper - 0.5 * np.pi) / (2.0 * np.pi))
    min_k_lo = np.ceil((lower + 0.5 * np.pi) / (2.0 * np.pi))
    min_k_hi = np.floor((upper + 0.5 * np.pi) / (2.0 * np.pi))
    sin_max[(max_k_lo <= max_k_hi) | full_period] = 1.0
    sin_min[(min_k_lo <= min_k_hi) | full_period] = -1.0
    return sin_min, sin_max


def _objective(y, Q, q, alpha):
    return 0.5 * float(y @ (Q @ y)) + float(q @ y) + alpha * float(np.sin(y).sum())


def _armijo_guard(initial_step, Q, q, alpha, lower, upper, config):
    """Safeguard the curvature step on a box-constrained reference point."""
    y = np.clip(np.zeros_like(q), lower, upper)
    grad = Q @ y + q + alpha * np.cos(y)
    value = _objective(y, Q, q, alpha)
    step = initial_step
    contraction = float(config.get("armijo_backtrack", 0.5))
    constant = float(config.get("armijo_constant", 1e-4))
    max_backtracks = max(0, int(config.get("armijo_max_backtracks", 12)))
    if not (0.0 < contraction < 1.0):
        raise ValueError("armijo_backtrack must lie strictly between zero and one")
    if not (0.0 < constant < 1.0):
        raise ValueError("armijo_constant must lie strictly between zero and one")

    for _ in range(max_backtracks + 1):
        trial = np.clip(y - step * grad, lower, upper)
        displacement = trial - y
        rhs = value + constant * float(grad @ displacement)
        if _objective(trial, Q, q, alpha) <= rhs:
            return step
        step *= contraction
    return step


def solve(problem, config):
    config = {} if config is None else config
    Q = np.asarray(problem["Q"], dtype=float)
    q = np.asarray(problem["q"], dtype=float)
    M = np.asarray(problem["M"], dtype=float)
    b = np.asarray(problem["b"], dtype=float)
    lower = np.asarray(problem["lower"], dtype=float)
    upper = np.asarray(problem["upper"], dtype=float)
    alpha = float(problem["alpha"])
    d = q.size

    validate_shapes = bool(config.get("validate_shapes", True))
    validate_finite = bool(config.get("validate_finite", True))
    _validate_inputs(
        Q, q, M, b, lower, upper, alpha, validate_shapes, validate_finite
    )

    use_exact_extrema = bool(config.get("use_exact_sine_extrema", True))
    use_convexity_test = bool(config.get("use_strong_convexity_test", True))
    use_lipschitz_bound = bool(config.get("use_lipschitz_bound", True))
    use_inverse_step = bool(config.get("use_inverse_lipschitz_step", True))
    use_armijo = bool(config.get("use_armijo_guard", True))

    if use_exact_extrema:
        sin_min, sin_max = _sine_interval_extrema(lower, upper)
    else:
        # Safe ablation: discard interval information rather than use an
        # endpoint-only estimate that can underestimate curvature.
        sin_min = -np.ones(d)
        sin_max = np.ones(d)

    symmetric_Q = 0.5 * (Q + Q.T)
    if use_convexity_test:
        lower_hessian = symmetric_Q - alpha * np.diag(sin_max)
        strong_convexity_margin = float(np.linalg.eigvalsh(lower_hessian)[0])
        certified = strong_convexity_margin > float(
            config.get("strong_convexity_tolerance", 0.0)
        )
    else:
        certified = True

    if use_lipschitz_bound:
        upper_hessian = symmetric_Q - alpha * np.diag(sin_min)
        lipschitz = float(np.linalg.eigvalsh(upper_hessian)[-1])
    else:
        # Global safe bound used when the interval-curvature bound is ablated.
        lipschitz = float(np.linalg.norm(symmetric_Q, 2) + abs(alpha))
    lipschitz = max(lipschitz, float(config.get("lipschitz_floor", 1e-12)))

    if use_inverse_step:
        step = float(config.get("step_scale", 1.0)) / lipschitz
    else:
        step = float(config.get("step", 0.08))
    if use_convexity_test and not certified:
        step = min(step, float(config.get("uncertified_step", 0.08)))
    step = min(step, float(config.get("max_step", 1e6)))
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("the selected step must be positive and finite")
    if use_armijo:
        step = _armijo_guard(step, Q, q, alpha, lower, upper, config)

    iterations = max(0, int(config.get("iterations", 40)))
    A, AAT_inv_AT = _cached_projection_factors(M, d)
    target = np.r_[b, np.zeros(d)]
    proj_target = AAT_inv_AT @ target
    z = np.zeros(2 * d, dtype=float)
    if iterations == 0:
        return z[:d].copy()

    projected = z
    for _ in range(iterations):
        x = z.copy()
        x[d:] = np.clip(x[d:], lower, upper)
        grad_y = Q @ x[:d] + q + alpha * np.cos(x[:d])
        v = 2.0 * x - z
        v[:d] -= step * grad_y
        projected = v - AAT_inv_AT @ (A @ v) + proj_target
        z += projected - x

    result = projected[:d].copy()
    if result.shape != (d,) or not np.all(np.isfinite(result)):
        raise FloatingPointError("solver produced a non-finite or malformed output")
    return result
