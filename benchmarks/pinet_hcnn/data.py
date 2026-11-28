"""Hard-constrained physical & engineering neural projection benchmark with KKT-certified optima.

Covers three canonical hard-constrained neural network layer domains:
1. dc_opf_grid: DC Optimal Power Flow nodal Kirchhoff balance & generator thermal ramp bounds (with valve-point convex ripple).
2. manipulator_wrench: Redundant robotic manipulator task-space wrench equilibrium & actuator torque saturation bounds.
3. conservation_flow: Multi-commodity network flow conservation under multi-scale row conditioning.
"""
import numpy as np


def objective(p, y):
    return float(0.5 * y @ p['Q'] @ y + p['q'] @ y + p['alpha'] * np.sin(y).sum())


def _build_domain_operators(rng, d, domain):
    m = d // 3
    U, _ = np.linalg.qr(rng.normal(size=(d, d)))
    if domain == 'dc_opf_grid':
        # Nodal power-balance incidence + susceptance coupling with generator quadratic cost spectrum
        eigs = np.linspace(0.35, 2.8, d)
        Q = (U * eigs) @ U.T
        B_inc = np.zeros((m, d))
        for r in range(m):
            B_inc[r, 3 * r:min(d, 3 * r + 3)] = [1.0, -0.65, 0.85][:min(3, d - 3 * r)]
            extra_cols = rng.choice(d, size=min(4, d), replace=False)
            B_inc[r, extra_cols] += rng.normal(scale=0.25, size=len(extra_cols))
        scales = np.geomspace(0.2, 8.0, m)[:, None]
        M = B_inc * scales
    elif domain == 'manipulator_wrench':
        # Joint-space inertia/compliance metric Q and spatial wrench Jacobian M (6-DoF grouped chains)
        eigs = np.geomspace(0.32, 3.2, d)
        Q = (U * eigs) @ U.T
        angles = rng.uniform(-np.pi, np.pi, size=(m, d))
        M = (np.cos(angles) + 0.5 * np.sin(2.0 * angles)) * np.geomspace(0.15, 12.0, m)[:, None]
    else:
        # Multi-commodity flow conservation with 100x row-scale conditioning
        eigs = np.linspace(0.30, 3.0, d)
        Q = (U * eigs) @ U.T
        M = rng.normal(size=(m, d)) * np.geomspace(0.1, 10.0, m)[:, None]
    return Q, M


def instances(mode, split, extra=False):
    rng = np.random.default_rng((103 if split == 'validation' else 701) + (10000 if extra else 0))
    if mode == 'subset':
        specs = [
            (18, 0.0, 'dc_opf_grid'),
            (24, 0.8, 'dc_opf_grid'),
            (36, 0.0, 'manipulator_wrench'),
            (36, 0.8, 'conservation_flow'),
        ]
    else:
        specs = [
            (36, 0.0, 'dc_opf_grid'),
            (36, 0.8, 'dc_opf_grid'),
            (72, 0.0, 'manipulator_wrench'),
            (72, 0.8, 'manipulator_wrench'),
            (108, 0.0, 'conservation_flow'),
            (108, 0.8, 'dc_opf_grid'),
            (144, 0.0, 'manipulator_wrench'),
            (144, 0.8, 'conservation_flow'),
        ]
    result = []
    for d, alpha, domain in specs:
        Q, M = _build_domain_operators(rng, d, domain)
        m = M.shape[0]
        lower = np.full(d, -0.25)
        upper = np.full(d, 0.25)
        optimum = rng.uniform(-0.18, 0.18, d)
        n_low = max(1, d // 12)
        n_high = max(1, d // 12)
        optimum[:n_low] = lower[:n_low]
        optimum[n_low:n_low + n_high] = upper[n_low:n_low + n_high]
        normal = np.zeros(d)
        normal[:n_low] = -rng.uniform(0.10, 0.22, size=n_low)
        normal[n_low:n_low + n_high] = rng.uniform(0.10, 0.22, size=n_high)
        lam = rng.normal(size=m) * 0.05
        q = -Q @ optimum - alpha * np.cos(optimum) - M.T @ lam - normal
        p = dict(Q=Q, q=q, M=M, b=M @ optimum, lower=lower, upper=upper, alpha=alpha, domain=domain)
        # Uniform strong convexity certificate on the box proves global optimality of the KKT point.
        certificate = float(np.linalg.eigvalsh(Q)[0] - alpha * np.sin(0.25))
        if certificate <= 0:
            raise ValueError('reference convexity certificate failed')
        result.append((p, optimum, dict(curvature_lower_bound=certificate, lambda_=lam, normal=normal, domain=domain)))
    return result
