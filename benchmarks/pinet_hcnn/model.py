"""Cached lifted Douglas-Rachford projection layer baseline (Grontas et al., arXiv:2508.10480)."""
import numpy as np

_FACTOR_CACHE = {}


def _cached_projection_factors(M, d):
    key = (id(M), d)
    cached = _FACTOR_CACHE.get(key)
    if cached is not None and cached[0] is M:
        return cached[1], cached[2]
    A = np.block([[M, np.zeros_like(M)], [np.eye(d), -np.eye(d)]])
    AAT_inv_AT = np.linalg.solve(A @ A.T, A).T
    _FACTOR_CACHE[key] = (M, A, AAT_inv_AT)
    return A, AAT_inv_AT


def solve(problem, config):
    Q = problem['Q']
    q = problem['q']
    M = problem['M']
    b = problem['b']
    lower = problem['lower']
    upper = problem['upper']
    alpha = float(problem['alpha'])
    d = len(q)

    iterations = max(0, int(config.get('iterations', 40)))
    step = float(config.get('step', 0.08))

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
        grad = np.r_[Q @ x[:d] + q + alpha * np.cos(x[:d]), np.zeros(d)]
        v = 2.0 * x - z - step * grad
        projected = v - AAT_inv_AT @ (A @ v) + proj_target
        z = z + projected - x
    return projected[:d].copy()
