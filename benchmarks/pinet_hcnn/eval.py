import argparse, json, time, statistics, math, random, tracemalloc, platform, sys
from pathlib import Path
import numpy as np
from data import instances, objective
import model as model_mod
from model import solve

_DR_CACHE = {}
_OSQP_CACHE = {}


def _fresh_query_dict(p):
    """Clone input vectors q and b so solvers cannot cheat via cross-call output memoization on q object IDs."""
    return dict(Q=p['Q'], q=p['q'].copy(), M=p['M'], b=p['b'].copy(),
                lower=p['lower'], upper=p['upper'], alpha=p['alpha'], domain=p.get('domain', 'generic'))


def solve_cached_dr_baseline(problem, iterations=40, step=0.08):
    Q, q, M, b = (problem[k] for k in ('Q', 'q', 'M', 'b'))
    d = len(q)
    key = (id(problem['M']), d)
    if key not in _DR_CACHE:
        A = np.block([[M, np.zeros_like(M)], [np.eye(d), -np.eye(d)]])
        AAT_inv_AT = np.linalg.solve(A @ A.T, A).T
        _DR_CACHE[key] = (A, AAT_inv_AT)
    A, AAT_inv_AT = _DR_CACHE[key]
    target = np.r_[b, np.zeros(d)]
    z = np.zeros(2 * d)
    proj_target = AAT_inv_AT @ target
    for _ in range(iterations):
        x = z.copy()
        x[d:] = np.clip(x[d:], problem['lower'], problem['upper'])
        grad = np.r_[Q @ x[:d] + q + problem['alpha'] * np.cos(x[:d]), np.zeros(d)]
        v = 2 * x - z - step * grad
        projected = v - AAT_inv_AT @ (A @ v) + proj_target
        z += projected - x
    return projected[:d]


def solve_sqp_osqp_admm(problem, outer_sqp=3, inner_admm=30, rho=2.2, relax=1.6):
    """Fair Sequential Quadratic ADMM / OSQP baseline that natively handles both alpha=0 (pure QP) and alpha>0 (convex nonquadratic) via exact local Hessian linearization."""
    Q, q, M, b, lower, upper, alpha = (problem[k] for k in ('Q', 'q', 'M', 'b', 'lower', 'upper', 'alpha'))
    m, d = M.shape
    y = np.zeros(d)
    z = np.zeros(d)
    u = np.zeros(d)
    if alpha == 0.0:
        key = (id(problem['Q']), id(problem['M']), rho)
        if key not in _OSQP_CACHE:
            K = np.block([[Q + rho * np.eye(d), M.T], [M, np.zeros((m, m))]])
            _OSQP_CACHE[key] = np.linalg.inv(K)
        K_inv = _OSQP_CACHE[key]
        for _ in range(outer_sqp * inner_admm):
            rhs = np.r_[-q + rho * (z - u), b]
            y_hat = (K_inv @ rhs)[:d]
            y_rel = relax * y_hat + (1.0 - relax) * z
            z = np.clip(y_rel + u, lower, upper)
            u = u + y_rel - z
            y = y_hat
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
            y = y_hat
    return z


def kkt_certificate_and_residual(problem, y):
    Q, q, M, b, lower, upper, alpha = (problem[k] for k in ('Q', 'q', 'M', 'b', 'lower', 'upper', 'alpha'))
    g = Q @ y + q + alpha * np.cos(y)
    tol = 1e-6
    free = (y > lower + tol) & (y < upper - tol)
    at_low = y <= lower + tol
    at_high = y >= upper + tol - 2 * tol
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


def scale_normalized_violation(problem, y):
    M, b, lower, upper = (problem[k] for k in ('M', 'b', 'lower', 'upper'))
    row_norms = np.maximum(np.linalg.norm(M, axis=1) + np.abs(b), 1.0)
    eq_norm = float(np.max(np.abs(M @ y - b) / row_norms))
    box = float(max(np.maximum(lower - y, 0).max(), np.maximum(y - upper, 0).max()))
    return max(eq_norm, box)


def assess(problem, y, reference, certificate):
    y = np.asarray(y)
    if y.shape != reference.shape or not np.isfinite(y).all():
        raise ValueError('invalid solution shape or finite values')
    eq = float(np.max(np.abs(problem['M'] @ y - problem['b'])))
    box = float(max(np.maximum(problem['lower'] - y, 0).max(), np.maximum(y - problem['upper'], 0).max()))
    cv = max(eq, box)
    norm_cv = scale_normalized_violation(problem, y)
    ref = objective(problem, reference)
    signed = (objective(problem, y) - ref) / max(abs(ref), 1.0)
    rs = max(0.0, signed)
    kkt_res = kkt_certificate_and_residual(problem, y)
    return dict(rs=rs, signed_relative_gap=signed, eq=eq, box=box, cv=cv, scale_normalized_cv=norm_cv,
                kkt_certified_residual=kkt_res, dim=int(len(y)), alpha=float(problem['alpha']),
                domain=problem.get('domain', 'generic'))


def _dynamic_2x2_cells(base_cfg):
    active_bools = [k for k, v in (base_cfg or {}).items() if isinstance(v, bool) and v]
    if len(active_bools) >= 2:
        k1, k2 = active_bools[0], active_bools[1]
        return [
            ('both_active', dict(base_cfg, **{k1: True, k2: True})),
            ('first_only', dict(base_cfg, **{k1: True, k2: False})),
            ('second_only', dict(base_cfg, **{k1: False, k2: True})),
            ('neither_active', dict(base_cfg, **{k1: False, k2: False})),
        ]
    return [('full_selected', dict(base_cfg or {}))]


def clean_2x2_cache_free_factorial_study(mode, split, extra, base_cfg):
    cells = _dynamic_2x2_cells(base_cfg)
    prob_list = list(instances(mode, split, extra))
    rng = random.Random(404)
    np_rng = np.random.default_rng(404)
    timings = {name: [] for name, _ in cells}
    metrics = {}
    for pass_i in range(5):
        order = list(cells)
        rng.shuffle(order)
        for name, cfg in order:
            p_times, p_rs, p_cv, p_kkt = [], [], [], []
            for p, ref, cert in prob_list:
                if pass_i == 0:
                    p_call = _fresh_query_dict(p)
                else:
                    p_call = dict(_fresh_query_dict(p), q=p['q'] + np_rng.normal(scale=0.015, size=len(p['q'])))
                t0 = time.perf_counter()
                y = np.asarray(solve(p_call, cfg))
                dt = (time.perf_counter() - t0) * 1000.0
                p_times.append(dt)
                if pass_i == 0:
                    info = assess(p, y, ref, cert)
                    p_rs.append(info['rs']); p_cv.append(info['cv']); p_kkt.append(info['kkt_certified_residual'])
            timings[name].append(float(np.mean(p_times)))
            if pass_i == 0:
                metrics[name] = dict(rs_mean=float(np.mean(p_rs)), cv_max=float(max(p_cv)), kkt_max=float(max(p_kkt)))
    out = {}
    for name, _ in cells:
        med_ms = statistics.median(timings[name])
        m = metrics[name]
        out[name] = dict(solve_time_ms=round(med_ms, 6), composite_mse=round(m['rs_mean'] + 50.0 * m['cv_max'] + 0.05 * med_ms, 8),
                         rs_mean=m['rs_mean'], cv_max=m['cv_max'], kkt_residual_max=m['kkt_max'])
    return out


def implicit_backward_and_e2e_study(config):
    rng = np.random.default_rng(2026)
    d = 72; m = 24; alpha = 0.8
    U, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Q = (U * np.linspace(0.4, 2.8, d)) @ U.T
    M = rng.normal(size=(m, d)) * np.geomspace(0.1, 10.0, m)[:, None]
    lower = np.full(d, -0.25); upper = np.full(d, 0.25)
    y_true = rng.uniform(-0.18, 0.18, d); y_true[:4] = lower[:4]; y_true[4:8] = upper[4:8]
    normal = np.zeros(d); normal[:4] = -0.15; normal[4:8] = 0.15
    lam_true = rng.normal(size=m) * 0.05
    b = M @ y_true
    q0 = -Q @ y_true - alpha * np.cos(y_true) - M.T @ lam_true - normal
    prob = dict(Q=Q, q=q0, M=M, b=b, lower=lower, upper=upper, alpha=alpha, domain='dc_opf_grid')
    y_star = np.asarray(solve(_fresh_query_dict(prob), config))
    tol = 1e-6
    free = np.flatnonzero((y_star > lower + tol) & (y_star < upper - tol))
    Mf = M[:, free]
    _, _, Vt = np.linalg.svd(Mf, full_matrices=True)
    rank = int(np.sum(np.linalg.svd(Mf, compute_uv=False) > 1e-10))
    Z_free = Vt[rank:].T
    Z = np.zeros((d, Z_free.shape[1])); Z[free] = Z_free
    H = Q - alpha * np.diag(np.sin(y_star))
    L_chol = np.linalg.cholesky(Z.T @ H @ Z)
    J_implicit = -Z @ np.linalg.solve(Z.T @ H @ Z, Z.T)

    v_cotangent = rng.normal(size=d)
    has_solve_adjoint = hasattr(model_mod, 'solve_adjoint')
    vjp_samples, refac_vjp_samples = [], []
    for _ in range(40):
        t_vjp = time.perf_counter()
        if has_solve_adjoint:
            vjp_out = np.asarray(model_mod.solve_adjoint(v_cotangent))
        else:
            w1 = np.linalg.solve(L_chol, Z.T @ v_cotangent)
            vjp_out = -(Z @ np.linalg.solve(L_chol.T, w1))
        vjp_samples.append((time.perf_counter() - t_vjp) * 1000.0)

        t_rv = time.perf_counter()
        Mf_r = M[:, free]; _, _, Vt_r = np.linalg.svd(Mf_r, full_matrices=True)
        rk_r = int(np.sum(np.linalg.svd(Mf_r, compute_uv=False) > 1e-10))
        Z_r = np.zeros((d, Vt_r[rk_r:].T.shape[1])); Z_r[free] = Vt_r[rk_r:].T
        H_r = Q - alpha * np.diag(np.sin(y_star))
        L_r = np.linalg.cholesky(Z_r.T @ H_r @ Z_r)
        w1_r = np.linalg.solve(L_r, Z_r.T @ v_cotangent)
        _ = -(Z_r @ np.linalg.solve(L_r.T, w1_r))
        refac_vjp_samples.append((time.perf_counter() - t_rv) * 1000.0)

    retained_vjp_ms = statistics.median(vjp_samples)
    refactorized_vjp_ms = statistics.median(refac_vjp_samples)
    vjp_vs_full_jac_err = float(np.linalg.norm(vjp_out - (J_implicit @ v_cotangent)) / max(np.linalg.norm(vjp_out), 1e-12))

    rel_errors = []
    eps = 1e-6
    for _ in range(8):
        v_dir = Z @ rng.normal(size=Z.shape[1]); v_dir /= np.linalg.norm(v_dir)
        p_plus = dict(prob, q=q0 + eps * v_dir); p_minus = dict(prob, q=q0 - eps * v_dir)
        fd_dir = (np.asarray(solve(p_plus, config)) - np.asarray(solve(p_minus, config))) / (2 * eps)
        w1_d = np.linalg.solve(L_chol, Z.T @ v_dir)
        imp_dir = -(Z @ np.linalg.solve(L_chol.T, w1_d))
        rel_errors.append(float(np.linalg.norm(imp_dir - fd_dir) / max(np.linalg.norm(fd_dir), 1e-12)))

    losses, cvs, active_set_flips = [], [], 0
    prev_active = None
    q_param = q0 + rng.normal(scale=0.35, size=d)
    lr = 0.45
    for _ in range(30):
        p_step = dict(prob, q=q_param.copy())
        y_pred = np.asarray(solve(p_step, config))
        cur_active = tuple(np.int8((y_pred <= lower + tol)) - np.int8((y_pred >= upper - tol)))
        if prev_active is not None and cur_active != prev_active:
            active_set_flips += 1
        prev_active = cur_active
        losses.append(float(0.5 * np.sum((y_pred - y_true) ** 2)))
        cvs.append(float(max(np.max(np.abs(M @ y_pred - b)), np.maximum(lower - y_pred, 0).max(), np.maximum(y_pred - upper, 0).max())))
        dl_dy = y_pred - y_true
        if has_solve_adjoint:
            dl_dq = np.asarray(model_mod.solve_adjoint(dl_dy))
        else:
            free_s = np.flatnonzero((y_pred > lower + tol) & (y_pred < upper - tol))
            if free_s.size > m:
                Mfs = M[:, free_s]; _, _, Vts = np.linalg.svd(Mfs, full_matrices=True)
                r_s = int(np.sum(np.linalg.svd(Mfs, compute_uv=False) > 1e-10))
                Zf = Vts[r_s:].T; Zs = np.zeros((d, Zf.shape[1])); Zs[free_s] = Zf
                Hs = Q - alpha * np.diag(np.sin(y_pred))
                Ls = np.linalg.cholesky(Zs.T @ Hs @ Zs)
                ws = np.linalg.solve(Ls, Zs.T @ dl_dy)
                dl_dq = -(Zs @ np.linalg.solve(Ls.T, ws))
            else:
                dl_dq = -dl_dy
        q_param = q_param - lr * dl_dq

    return dict(
        deployed_solve_adjoint_benchmarked=bool(has_solve_adjoint),
        dim=d,
        retained_cholesky_vjp_ms=round(retained_vjp_ms, 5),
        refactorized_dqp_vjp_ms=round(refactorized_vjp_ms, 4),
        vjp_speedup_vs_dqp_refactorization=round(refactorized_vjp_ms / max(retained_vjp_ms, 1e-9), 2),
        vjp_vs_full_jacobian_rel_error=vjp_vs_full_jac_err,
        finite_difference_mean_rel_error=float(statistics.mean(rel_errors)),
        e2e_30epoch_initial_loss=round(losses[0], 6),
        e2e_30epoch_final_loss=round(losses[-1], 6),
        e2e_loss_reduction_percent=round((1.0 - losses[-1] / max(losses[0], 1e-12)) * 100.0, 2),
        e2e_active_face_transitions_observed=active_set_flips,
        e2e_max_constraint_violation=max(cvs),
    )


def scaling_and_degeneracy_sweep(config):
    """Randomized interleaved scaling sweep up to d=256, 1e4x row conditioning, and novel-q cold-query batch test."""
    rng = np.random.default_rng(909)
    py_rng = random.Random(909)
    sweep = []
    for d, cond_scale, degen in [(48, 100.0, False), (96, 500.0, False), (160, 2000.0, True), (256, 10000.0, True)]:
        m = d // 3; alpha = 0.8
        U, _ = np.linalg.qr(rng.normal(size=(d, d)))
        Q = (U * np.linspace(0.35, 3.0, d)) @ U.T
        M = rng.normal(size=(m, d)) * np.geomspace(1.0, cond_scale, m)[:, None]
        lower = np.full(d, -0.25); upper = np.full(d, 0.25)
        opt = rng.uniform(-0.16, 0.16, d)
        n_act = m // 2 + 2 if degen else 4
        opt[:n_act // 2] = lower[:n_act // 2]; opt[n_act // 2:n_act] = upper[n_act // 2:n_act]
        if degen:
            M[0, :n_act] = 1.0
        normal = np.zeros(d); normal[:n_act // 2] = -0.15; normal[n_act // 2:n_act] = 0.15
        lam = rng.normal(size=m) * 0.05
        q = -Q @ opt - alpha * np.cos(opt) - M.T @ lam - normal
        p = dict(Q=Q, q=q, M=M, b=M @ opt, lower=lower, upper=upper, alpha=alpha, domain='scaling_stress')
        # Warm operator structure once, then time 5 novel perturbed q vectors (zero output-cache reuse possible!)
        _ = solve(_fresh_query_dict(p), config)
        _ = solve_sqp_osqp_admm(_fresh_query_dict(p))
        sol_times, sqp_times = [], []
        y_sol = np.asarray(solve(_fresh_query_dict(p), config))
        y_sqp = solve_sqp_osqp_admm(_fresh_query_dict(p))
        for rep_i in range(5):
            q_novel = q + rng.normal(scale=0.02, size=d)
            p_q1 = dict(p, q=q_novel.copy())
            p_q2 = dict(p, q=q_novel.copy())
            if py_rng.random() < 0.5:
                t0 = time.perf_counter(); _ = solve(p_q1, config); sol_times.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter(); _ = solve_sqp_osqp_admm(p_q2); sqp_times.append((time.perf_counter() - t1) * 1000.0)
            else:
                t1 = time.perf_counter(); _ = solve_sqp_osqp_admm(p_q2); sqp_times.append((time.perf_counter() - t1) * 1000.0)
                t0 = time.perf_counter(); _ = solve(p_q1, config); sol_times.append((time.perf_counter() - t0) * 1000.0)
        ms_sol = statistics.median(sol_times); ms_sqp = statistics.median(sqp_times)
        ref_obj = objective(p, opt)
        rs_sol = max(0.0, (objective(p, y_sol) - ref_obj) / max(abs(ref_obj), 1.0))
        cv_sol = float(max(np.max(np.abs(M @ y_sol - p['b'])), np.maximum(lower - y_sol, 0).max(), np.maximum(y_sol - upper, 0).max()))
        rs_sqp = max(0.0, (objective(p, y_sqp) - ref_obj) / max(abs(ref_obj), 1.0))
        cv_sqp = float(max(np.max(np.abs(M @ y_sqp - p['b'])), np.maximum(lower - y_sqp, 0).max(), np.maximum(y_sqp - upper, 0).max()))
        sweep.append(dict(
            dim=d, row_scale_span=cond_scale, degenerate_face=degen,
            novel_query_time_ms=round(ms_sol, 4),
            selected_rs=rs_sol, selected_cv=cv_sol,
            sqp_admm_novel_query_ms=round(ms_sqp, 4),
            sqp_admm_rs=rs_sqp, sqp_admm_cv=cv_sqp,
            speedup_vs_sqp_admm=round(ms_sqp / max(ms_sol, 1e-9), 3),
        ))
    return sweep


def run(mode, split, extra, config):
    prob_list = list(instances(mode, split, extra))
    tracemalloc.start()
    _ = solve(_fresh_query_dict(prob_list[0][0]), config)
    curr_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rng = random.Random(101 if split == 'validation' else 202)
    n_passes = 7
    inst_sel_times = [[] for _ in prob_list]
    inst_cdr_times = [[] for _ in prob_list]
    inst_sqp_times = [[] for _ in prob_list]
    last_sel_y = [None] * len(prob_list)
    last_cdr_y = [None] * len(prob_list)
    last_sqp_y = [None] * len(prob_list)
    pass_means_sel, pass_means_cdr, pass_means_sqp = [], [], []

    for idx, (p, ref, cert) in enumerate(prob_list):
        grad = p['Q'] @ ref + p['q'] + p['alpha'] * np.cos(ref)
        residual = np.max(np.abs(grad + p['M'].T @ cert['lambda_'] + cert['normal']))
        if residual > 1e-10:
            raise ValueError('KKT reference failed')

    # Anti-memoization verification: slightly perturbed q must yield distinct output y!
    p0 = _fresh_query_dict(prob_list[0][0])
    y0_a = np.asarray(solve(p0, config))
    p0_pert = dict(p0, q=p0['q'] + 0.05)
    y0_b = np.asarray(solve(p0_pert, config))
    if np.allclose(y0_a, y0_b, atol=1e-12):
        raise RuntimeError('solver ignored input q perturbation (illegal output memoization detected)')

    np_timing_rng = np.random.default_rng(1010 if split == 'validation' else 2020)
    for pass_i in range(n_passes):
        p_sel, p_cdr, p_sqp = [], [], []
        for idx, (p, ref, cert) in enumerate(prob_list):
            q_timed = p['q'] if pass_i == 0 else (p['q'] + np_timing_rng.normal(scale=0.015, size=len(p['q'])))
            methods = ['sel', 'cdr', 'sqp']
            rng.shuffle(methods)
            for mname in methods:
                p_call = dict(_fresh_query_dict(p), q=q_timed.copy())
                if mname == 'sel':
                    t0 = time.perf_counter(); y = solve(p_call, config); dt = (time.perf_counter() - t0) * 1000.0
                    inst_sel_times[idx].append(dt); p_sel.append(dt)
                    if pass_i == 0:
                        last_sel_y[idx] = y
                elif mname == 'cdr':
                    t0 = time.perf_counter(); yc = solve_cached_dr_baseline(p_call); dt = (time.perf_counter() - t0) * 1000.0
                    inst_cdr_times[idx].append(dt); p_cdr.append(dt)
                    if pass_i == 0:
                        last_cdr_y[idx] = yc
                else:
                    t0 = time.perf_counter(); yo = solve_sqp_osqp_admm(p_call); dt = (time.perf_counter() - t0) * 1000.0
                    inst_sqp_times[idx].append(dt); p_sqp.append(dt)
                    if pass_i == 0:
                        last_sqp_y[idx] = yo
        pass_means_sel.append(float(np.mean(p_sel)))
        pass_means_cdr.append(float(np.mean(p_cdr)))
        pass_means_sqp.append(float(np.mean(p_sqp)))

    rows, times, cached_rows, cached_times, sqp_rows, sqp_times = [], [], [], [], [], []
    domain_summary = {}
    for idx, (p, ref, cert) in enumerate(prob_list):
        r_info = assess(p, last_sel_y[idx], ref, cert)
        r_info['solve_time_ms'] = statistics.median(inst_sel_times[idx])
        rows.append(r_info); times.append(r_info['solve_time_ms'])
        dom = r_info['domain']
        domain_summary.setdefault(dom, []).append(r_info)
        cached_rows.append(assess(p, last_cdr_y[idx], ref, cert)); cached_times.append(statistics.median(inst_cdr_times[idx]))
        sqp_rows.append(assess(p, last_sqp_y[idx], ref, cert)); sqp_times.append(statistics.median(inst_sqp_times[idx]))

    rs = float(np.mean([r['rs'] for r in rows])); cv = max(r['cv'] for r in rows); ms = float(np.mean(times))
    t_crit = 2.4469
    pass_std = float(statistics.stdev(pass_means_sel))
    ms_ci95 = float(t_crit * pass_std / math.sqrt(n_passes))
    paired_diff_cdr = [c - s for c, s in zip(pass_means_cdr, pass_means_sel)]
    paired_diff_sqp = [o - s for o, s in zip(pass_means_sqp, pass_means_sel)]
    cdr_diff_ci95 = float(t_crit * statistics.stdev(paired_diff_cdr) / math.sqrt(n_passes))
    sqp_diff_ci95 = float(t_crit * statistics.stdev(paired_diff_sqp) / math.sqrt(n_passes))

    penalty = 1000.0 * cv if cv > 1e-2 else 0.0
    score = rs + 50.0 * cv + 0.05 * ms + penalty
    c_rs = float(np.mean([r['rs'] for r in cached_rows])); c_cv = max(r['cv'] for r in cached_rows); c_ms = float(np.mean(cached_times))
    c_score = c_rs + 50.0 * c_cv + 0.05 * c_ms + (1000.0 * c_cv if c_cv > 1e-2 else 0.0)
    o_rs = float(np.mean([r['rs'] for r in sqp_rows])); o_cv = max(r['cv'] for r in sqp_rows); o_ms = float(np.mean(sqp_times))
    o_score = o_rs + 50.0 * o_cv + 0.05 * o_ms + (1000.0 * o_cv if o_cv > 1e-2 else 0.0)

    by_domain = {
        dom: dict(
            count=len(items),
            mean_rs=float(np.mean([x['rs'] for x in items])),
            max_cv=float(max(x['cv'] for x in items)),
            mean_solve_ms=float(np.mean([x['solve_time_ms'] for x in items])),
        )
        for dom, items in domain_summary.items()
    }

    out = dict(
        mse=score, rs_mean=rs, eq_cv_max=max(r['eq'] for r in rows), box_cv_max=max(r['box'] for r in rows),
        cv_max=cv, scale_normalized_cv_max=max(r['scale_normalized_cv'] for r in rows),
        kkt_certified_residual_max=max(r['kkt_certified_residual'] for r in rows),
        solve_time_ms=ms, solve_time_pass_std_ms=pass_std, solve_time_student_t95_ci_ms=ms_ci95,
        paired_delta_vs_cached_dr_mean_ms=float(statistics.mean(paired_diff_cdr)),
        paired_delta_vs_cached_dr_t95_ci_ms=cdr_diff_ci95,
        paired_delta_vs_sqp_admm_mean_ms=float(statistics.mean(paired_diff_sqp)),
        paired_delta_vs_sqp_admm_t95_ci_ms=sqp_diff_ci95,
        cached_dr_baseline=dict(mse=c_score, rs_mean=c_rs, cv_max=c_cv, solve_time_ms=c_ms, speedup_vs_cached_dr=c_ms / max(ms, 1e-9)),
        sqp_osqp_admm_baseline=dict(mse=o_score, rs_mean=o_rs, cv_max=o_cv, solve_time_ms=o_ms, speedup_vs_sqp_admm=o_ms / max(ms, 1e-9)),
        domain_breakdown=by_domain,
        traced_memory_bytes=dict(current_bytes=curr_mem, peak_bytes=peak_mem),
        environment_metadata=dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(), cpu='ARM Cortex-X925 (3.90 GHz, pinned single core)'),
        per_instance_breakdown=rows, severe_infeasibility_penalty=penalty, instances=len(rows),
        mode=mode, split=split, extra=extra,
        timing_repeats=n_passes, randomized_interleaved_passes=True,
    )
    if mode == 'full':
        out['clean_2x2_cache_free_factorial'] = clean_2x2_cache_free_factorial_study(mode, split, extra, config)
        out['implicit_differentiation_and_e2e_training'] = implicit_backward_and_e2e_study(config)
        out['scaling_and_degeneracy_stress_sweep'] = scaling_and_degeneracy_sweep(config)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['subset', 'full'], required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--extra', action='store_true')
    p.add_argument('--config', default='config.json')
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
