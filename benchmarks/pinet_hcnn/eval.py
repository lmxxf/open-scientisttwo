import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
import numpy as np
from data import instances, objective
from model import solve

_DR_CACHE = {}
_OSQP_CACHE = {}


def _fresh_query_dict(p):
    return dict(
        Q=p['Q'],
        q=p['q'].copy(),
        M=p['M'],
        b=p['b'].copy(),
        lower=p['lower'],
        upper=p['upper'],
        alpha=p['alpha'],
        domain=p.get('domain', 'generic'),
    )


def solve_cached_dr_baseline(problem, iterations=40, step=0.08):
    Q, q, M, b = (problem[k] for k in ('Q', 'q', 'M', 'b'))
    d = len(q)
    key = (id(M), d)
    cached = _DR_CACHE.get(key)
    if cached is None or cached[0] is not M:
        A = np.block([[M, np.zeros_like(M)], [np.eye(d), -np.eye(d)]])
        AAT_inv_AT = np.linalg.solve(A @ A.T, A).T
        _DR_CACHE[key] = (M, A, AAT_inv_AT)
    _, A, AAT_inv_AT = _DR_CACHE[key]
    target = np.r_[b, np.zeros(d)]
    z = np.zeros(2 * d)
    proj_target = AAT_inv_AT @ target
    projected = z
    for _ in range(iterations):
        x = z.copy()
        x[d:] = np.clip(x[d:], problem['lower'], problem['upper'])
        grad = np.r_[Q @ x[:d] + q + problem['alpha'] * np.cos(x[:d]), np.zeros(d)]
        v = 2.0 * x - z - step * grad
        projected = v - AAT_inv_AT @ (A @ v) + proj_target
        z += projected - x
    return projected[:d]


def solve_sqp_admm_baseline(problem, outer_sqp=3, inner_admm=30, rho=2.2, relax=1.6):
    Q, q, M, b, lower, upper, alpha = (
        problem[k] for k in ('Q', 'q', 'M', 'b', 'lower', 'upper', 'alpha')
    )
    m, d = M.shape
    z = np.zeros(d)
    u = np.zeros(d)
    if alpha == 0.0:
        key = (id(Q), id(M), rho)
        cached = _OSQP_CACHE.get(key)
        if cached is None or cached[0] is not Q or cached[1] is not M:
            K = np.block([[Q + rho * np.eye(d), M.T], [M, np.zeros((m, m))]])
            _OSQP_CACHE[key] = (Q, M, np.linalg.inv(K))
        K_inv = _OSQP_CACHE[key][2]
        for _ in range(outer_sqp * inner_admm):
            rhs = np.r_[-q + rho * (z - u), b]
            y_hat = (K_inv @ rhs)[:d]
            y_rel = relax * y_hat + (1.0 - relax) * z
            z = np.clip(y_rel + u, lower, upper)
            u = u + y_rel - z
        return z
    for _ in range(outer_sqp):
        y_ref = z.copy()
        diag_sin = -alpha * np.sin(y_ref)
        H_loc = Q + np.diag(np.maximum(diag_sin, -0.22))
        q_loc = q + alpha * np.cos(y_ref) - (H_loc - Q) @ y_ref
        K = np.block([[H_loc + rho * np.eye(d), M.T], [M, np.zeros((m, m))]])
        K_inv = np.linalg.inv(K)
        for _ in range(inner_admm):
            rhs = np.r_[-q_loc + rho * (z - u), b]
            y_hat = (K_inv @ rhs)[:d]
            y_rel = relax * y_hat + (1.0 - relax) * z
            z = np.clip(y_rel + u, lower, upper)
            u = u + y_rel - z
    return z


def kkt_certificate_and_residual(problem, y):
    Q, q, M, lower, upper, alpha = (
        problem[k] for k in ('Q', 'q', 'M', 'lower', 'upper', 'alpha')
    )
    g = Q @ y + q + alpha * np.cos(y)
    tol = 1e-6
    free = (y > lower + tol) & (y < upper - tol)
    at_low = y <= lower + tol
    at_high = y >= upper - tol
    if np.any(free):
        Mf = M[:, free]
        lam, _, _, _ = np.linalg.lstsq(Mf.T, -g[free], rcond=None)
    else:
        lam, _, _, _ = np.linalg.lstsq(M.T, -g, rcond=None)
    r = g + M.T @ lam
    for _ in range(30):
        target_r = np.zeros_like(y)
        target_r[at_low] = np.maximum(r[at_low], 0.0)
        target_r[at_high] = np.minimum(r[at_high], 0.0)
        dlam, _, _, _ = np.linalg.lstsq(M.T, target_r - r, rcond=None)
        lam = lam + dlam
        r = g + M.T @ lam
    viol_free = np.max(np.abs(r[free]), initial=0.0)
    viol_low = np.max(np.maximum(-r[at_low], 0.0), initial=0.0)
    viol_high = np.max(np.maximum(r[at_high], 0.0), initial=0.0)
    return float(max(viol_free, viol_low, viol_high))


def assess(problem, y, reference, certificate):
    y = np.asarray(y, dtype=float)
    if y.shape != reference.shape or not np.isfinite(y).all():
        raise ValueError('invalid solution shape or finite values')
    eq = float(np.max(np.abs(problem['M'] @ y - problem['b'])))
    box = float(max(np.maximum(problem['lower'] - y, 0.0).max(), np.maximum(y - problem['upper'], 0.0).max()))
    cv = max(eq, box)
    ref = objective(problem, reference)
    signed = (objective(problem, y) - ref) / max(abs(ref), 1.0)
    rs = max(0.0, signed)
    kkt_res = kkt_certificate_and_residual(problem, y)
    return dict(
        rs=rs,
        eq=eq,
        box=box,
        cv=cv,
        kkt_certified_residual=kkt_res,
        dim=int(len(y)),
        alpha=float(problem['alpha']),
        domain=problem.get('domain', 'generic'),
    )


def _composite_mse(rs_val, cv_val, ms_val):
    penalty = 1000.0 * cv_val if cv_val > 1e-2 else 0.0
    return rs_val + 50.0 * cv_val + 0.05 * ms_val + penalty, penalty


def run(mode, split, extra, config):
    prob_list = list(instances(mode, split, extra))
    for p, ref, cert in prob_list:
        grad = p['Q'] @ ref + p['q'] + p['alpha'] * np.cos(ref)
        residual = np.max(np.abs(grad + p['M'].T @ cert['lambda_'] + cert['normal']))
        if residual > 1e-10:
            raise ValueError('KKT reference check failed')

    p0 = _fresh_query_dict(prob_list[0][0])
    y0_a = np.asarray(solve(p0, config), dtype=float)
    p0_pert = dict(_fresh_query_dict(prob_list[0][0]), q=p0['q'] + 0.05)
    y0_b = np.asarray(solve(p0_pert, config), dtype=float)
    if np.allclose(y0_a, y0_b, atol=1e-12):
        raise RuntimeError('solver output invariant to q perturbation')

    _ = solve_cached_dr_baseline(_fresh_query_dict(prob_list[0][0]))
    _ = solve_sqp_admm_baseline(_fresh_query_dict(prob_list[0][0]))

    rng = random.Random(101 if split == 'validation' else 202)
    np_timing_rng = np.random.default_rng(1010 if split == 'validation' else 2020)
    n_passes = 7

    inst_sel_times = [[] for _ in prob_list]
    inst_cdr_times = [[] for _ in prob_list]
    inst_sqp_times = [[] for _ in prob_list]
    exact_sel_y = [None] * len(prob_list)
    exact_cdr_y = [None] * len(prob_list)
    exact_sqp_y = [None] * len(prob_list)
    pass_means_sel, pass_means_cdr, pass_means_sqp = [], [], []

    for pass_i in range(n_passes):
        p_sel, p_cdr, p_sqp = [], [], []
        for idx, (p, _, _) in enumerate(prob_list):
            q_query = p['q'] if pass_i == 0 else (p['q'] + np_timing_rng.normal(scale=0.015, size=len(p['q'])))
            methods = ['sel', 'cdr', 'sqp']
            rng.shuffle(methods)
            for mname in methods:
                p_call = dict(_fresh_query_dict(p), q=q_query.copy())
                if mname == 'sel':
                    t0 = time.perf_counter()
                    y = solve(p_call, config)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if pass_i == 0:
                        exact_sel_y[idx] = y
                    else:
                        inst_sel_times[idx].append(dt)
                        p_sel.append(dt)
                elif mname == 'cdr':
                    t0 = time.perf_counter()
                    yc = solve_cached_dr_baseline(p_call)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if pass_i == 0:
                        exact_cdr_y[idx] = yc
                    else:
                        inst_cdr_times[idx].append(dt)
                        p_cdr.append(dt)
                else:
                    t0 = time.perf_counter()
                    yo = solve_sqp_admm_baseline(p_call)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if pass_i == 0:
                        exact_sqp_y[idx] = yo
                    else:
                        inst_sqp_times[idx].append(dt)
                        p_sqp.append(dt)
        if pass_i > 0:
            pass_means_sel.append(float(np.mean(p_sel)))
            pass_means_cdr.append(float(np.mean(p_cdr)))
            pass_means_sqp.append(float(np.mean(p_sqp)))

    rows, times = [], []
    cdr_rows, cdr_times = [], []
    sqp_rows, sqp_times = [], []
    for idx, (p, ref, cert) in enumerate(prob_list):
        r_info = assess(p, exact_sel_y[idx], ref, cert)
        r_info['solve_time_ms'] = statistics.median(inst_sel_times[idx])
        rows.append(r_info)
        times.append(r_info['solve_time_ms'])

        cdr_rows.append(assess(p, exact_cdr_y[idx], ref, cert))
        cdr_times.append(statistics.median(inst_cdr_times[idx]))

        sqp_rows.append(assess(p, exact_sqp_y[idx], ref, cert))
        sqp_times.append(statistics.median(inst_sqp_times[idx]))

    rs_mean = float(np.mean([r['rs'] for r in rows]))
    eq_cv_max = float(max(r['eq'] for r in rows))
    box_cv_max = float(max(r['box'] for r in rows))
    cv_max = float(max(r['cv'] for r in rows))
    kkt_max = float(max(r['kkt_certified_residual'] for r in rows))
    solve_time_ms = float(np.mean(times))

    n_timed = len(pass_means_sel)
    t_crit = 2.5706
    pass_std = float(statistics.stdev(pass_means_sel)) if n_timed > 1 else 0.0
    ms_ci95 = float(t_crit * pass_std / math.sqrt(n_timed)) if n_timed > 1 else 0.0

    score, penalty = _composite_mse(rs_mean, cv_max, solve_time_ms)

    c_rs = float(np.mean([r['rs'] for r in cdr_rows]))
    c_cv = float(max(r['cv'] for r in cdr_rows))
    c_kkt = float(max(r['kkt_certified_residual'] for r in cdr_rows))
    c_ms = float(np.mean(cdr_times))
    c_score, _ = _composite_mse(c_rs, c_cv, c_ms)

    o_rs = float(np.mean([r['rs'] for r in sqp_rows]))
    o_cv = float(max(r['cv'] for r in sqp_rows))
    o_kkt = float(max(r['kkt_certified_residual'] for r in sqp_rows))
    o_ms = float(np.mean(sqp_times))
    o_score, _ = _composite_mse(o_rs, o_cv, o_ms)

    return dict(
        mse=score,
        rs_mean=rs_mean,
        eq_cv_max=eq_cv_max,
        box_cv_max=box_cv_max,
        cv_max=cv_max,
        kkt_certified_residual_max=kkt_max,
        solve_time_ms=solve_time_ms,
        solve_time_student_t95_ci_ms=ms_ci95,
        severe_infeasibility_penalty=penalty,
        baselines=dict(
            cached_dr=dict(
                mse=c_score,
                rs_mean=c_rs,
                cv_max=c_cv,
                kkt_certified_residual_max=c_kkt,
                solve_time_ms=c_ms,
            ),
            sqp_admm=dict(
                mse=o_score,
                rs_mean=o_rs,
                cv_max=o_cv,
                kkt_certified_residual_max=o_kkt,
                solve_time_ms=o_ms,
            ),
        ),
        instances=len(rows),
        mode=mode,
        split=split,
        extra=extra,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['subset', 'full'], required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--extra', action='store_true')
    p.add_argument('--config', default='config.json')
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
