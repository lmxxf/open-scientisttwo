"""Boundary-consistent single-emitter separable CMA-MAE optimizer."""

import math

import numpy as np

from public_api import archive_cell_indices


_DEFAULT_RESTART_TRIGGERS = (
    "no_archive_improvement_5_generations",
    "sigma_at_floor",
    "covariance_condition_above_1000000",
)


def _mirror_reflect(values, lower, upper):
    """Reflect arbitrary finite values into the closed interval [lower, upper]."""
    width = upper - lower
    folded = np.remainder(values - lower, 2.0 * width)
    return lower + np.where(folded <= width, folded, 2.0 * width - folded)


def optimize_qd(task, config=None):
    """Optimize a bounded QD task with boundary-corrected diagonal CMA-MAE."""
    cfg = {} if config is None else dict(config)
    rng = np.random.default_rng(int(task["seed"]))
    dim = int(task["dim"])
    grid_size = int(task["grid_size"])
    generations = int(task["budget_generations"])
    batch_size = int(task["batch_size"])
    lower = float(task["lower_bound"])
    upper = float(task["upper_bound"])
    evaluate_fn = task["evaluate_fn"]

    if dim <= 0 or grid_size <= 0 or batch_size <= 0 or generations < 0:
        raise ValueError(
            "dim, grid_size, and batch_size must be positive and "
            "budget_generations must be nonnegative"
        )
    if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
        raise ValueError("lower_bound and upper_bound must be finite and ordered")
    algorithm = str(cfg.get("algorithm", "boundary_corrected_sep_cma_mae"))
    if algorithm != "boundary_corrected_sep_cma_mae":
        raise ValueError("algorithm must be 'boundary_corrected_sep_cma_mae'")

    archive_lr = float(cfg.get("archive_lr", 0.05))
    sigma_init_scale = float(cfg.get("sigma_init_scale", 0.38))
    sigma_min = float(cfg.get("sigma_min", 0.001))
    sigma_max = float(cfg.get("sigma_max", 2.5))

    # Every independently removable CMA mechanism has an explicit ablation switch.
    use_paths = bool(cfg.get("evolution_paths", True))
    use_csa = bool(cfg.get("cumulative_step_size_adaptation", True))
    use_rank_one = bool(cfg.get("rank_one_update", True))
    use_rank_mu = bool(cfg.get("rank_mu_update", True))
    use_mirror = bool(cfg.get("use_mirror_reflection", True))
    use_realized = bool(cfg.get("use_realized_displacement", True))

    bound_handler = str(cfg.get("bound_handler", "mirror_reflection"))
    displacement = str(
        cfg.get("adaptation_displacement", "realized_post_bound")
    )
    restart_triggers = tuple(cfg.get("restart_triggers", _DEFAULT_RESTART_TRIGGERS))
    restart_distribution = str(
        cfg.get("restart_distribution", "uniform_full_domain")
    )
    restart_on_stagnation = bool(
        cfg.get("restart_on_no_archive_improvement", True)
    )
    restart_on_sigma_floor = bool(cfg.get("restart_on_sigma_floor", True))
    restart_on_condition = bool(
        cfg.get("restart_on_covariance_condition", True)
    )

    if not (0.0 < archive_lr <= 1.0):
        raise ValueError("archive_lr must be in (0, 1]")
    if not (
        np.isfinite(sigma_init_scale)
        and np.isfinite(sigma_min)
        and np.isfinite(sigma_max)
        and sigma_init_scale > 0.0
        and 0.0 < sigma_min <= sigma_max
    ):
        raise ValueError(
            "sigma parameters must be finite and satisfy "
            "sigma_init_scale > 0 and 0 < sigma_min <= sigma_max"
        )
    if bound_handler not in ("mirror_reflection", "clip"):
        raise ValueError("bound_handler must be 'mirror_reflection' or 'clip'")
    if displacement not in ("realized_post_bound", "sampled_pre_bound"):
        raise ValueError(
            "adaptation_displacement must be 'realized_post_bound' or "
            "'sampled_pre_bound'"
        )
    unknown_triggers = set(restart_triggers).difference(_DEFAULT_RESTART_TRIGGERS)
    if unknown_triggers:
        raise ValueError(f"unknown restart trigger(s): {sorted(unknown_triggers)}")
    if restart_distribution not in ("uniform_full_domain", "domain_center"):
        raise ValueError(
            "restart_distribution must be 'uniform_full_domain' or 'domain_center'"
        )

    archive_q = np.full((grid_size, grid_size), -np.inf, dtype=float)
    archive_x = np.zeros((grid_size, grid_size, dim), dtype=float)
    thresholds = np.zeros((grid_size, grid_size), dtype=float)

    mu = max(1, batch_size // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    weights /= np.sum(weights)
    mu_eff = 1.0 / float(weights @ weights)
    c_c = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c_sigma = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    c_one = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    c_mu = min(
        1.0 - c_one,
        2.0
        * (mu_eff - 2.0 + 1.0 / mu_eff)
        / ((dim + 2.0) ** 2 + mu_eff),
    )
    damping = (
        1.0
        + 2.0
        * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0)
        + c_sigma
    )
    expected_norm = math.sqrt(dim) * (
        1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim)
    )

    initial_sigma = float(
        np.clip(
            sigma_init_scale * math.sqrt(32.0 / max(dim, 16)),
            sigma_min,
            sigma_max,
        )
    )
    sigma = initial_sigma
    mean = np.full(dim, 0.5 * (lower + upper), dtype=float)
    diag_cov = np.ones(dim, dtype=float)
    path_c = np.zeros(dim, dtype=float)
    path_sigma = np.zeros(dim, dtype=float)
    stagnant_generations = 0
    generations_since_restart = 0

    active_triggers = set(restart_triggers)
    for _ in range(generations):
        old_mean = mean.copy()
        old_cov = diag_cov.copy()
        old_sigma = sigma

        samples = rng.normal(size=(batch_size, dim))
        sampled_steps = np.sqrt(old_cov) * samples
        proposed = old_mean + old_sigma * sampled_steps
        if use_mirror and bound_handler == "mirror_reflection":
            candidates = _mirror_reflect(proposed, lower, upper)
        else:
            # Clipping is the safe, finite ablation of mirror reflection.
            candidates = np.clip(proposed, lower, upper)

        qualities, descriptors = evaluate_fn(candidates)
        qualities = np.asarray(qualities, dtype=float)
        descriptors = np.asarray(descriptors, dtype=float)
        if qualities.shape != (batch_size,):
            raise ValueError(
                f"evaluate_fn qualities must have shape ({batch_size},)"
            )
        if descriptors.shape != (batch_size, 2):
            raise ValueError(
                f"evaluate_fn descriptors must have shape ({batch_size}, 2)"
            )
        if not (
            np.all(np.isfinite(qualities))
            and np.all(np.isfinite(descriptors))
        ):
            raise ValueError("evaluate_fn must return finite values")

        rows, cols = archive_cell_indices(descriptors, grid_size)
        improvements = np.empty(batch_size, dtype=float)
        archive_improved = False
        for index in range(batch_size):
            row, col = int(rows[index]), int(cols[index])
            quality = float(qualities[index])
            threshold = thresholds[row, col]
            improvements[index] = quality - threshold
            if quality > archive_q[row, col]:
                archive_q[row, col] = quality
                archive_x[row, col] = candidates[index]
                archive_improved = True
            if quality > threshold:
                thresholds[row, col] += archive_lr * (quality - threshold)

        selected = np.argsort(improvements, kind="stable")[::-1][:mu]
        if use_realized and displacement == "realized_post_bound":
            adaptation_steps = (candidates - old_mean) / old_sigma
        else:
            adaptation_steps = sampled_steps
        selected_steps = adaptation_steps[selected]
        weighted_step = weights @ selected_steps
        mean = np.clip(old_mean + old_sigma * weighted_step, lower, upper)
        whitened_step = weighted_step / np.sqrt(old_cov)

        if use_paths:
            path_sigma = (1.0 - c_sigma) * path_sigma + math.sqrt(
                c_sigma * (2.0 - c_sigma) * mu_eff
            ) * whitened_step
            sigma_statistic = path_sigma
        else:
            path_sigma.fill(0.0)
            sigma_statistic = math.sqrt(mu_eff) * whitened_step

        if use_csa:
            log_sigma = math.log(old_sigma) + (c_sigma / damping) * (
                np.linalg.norm(sigma_statistic) / expected_norm - 1.0
            )
            sigma = math.exp(
                float(
                    np.clip(
                        log_sigma, math.log(sigma_min), math.log(sigma_max)
                    )
                )
            )
        else:
            sigma = old_sigma

        if use_paths:
            path_scale = math.sqrt(
                max(
                    np.finfo(float).tiny,
                    1.0
                    - (1.0 - c_sigma)
                    ** (2.0 * (generations_since_restart + 1)),
                )
            )
            h_sigma = float(
                np.linalg.norm(path_sigma) / path_scale
                < (1.4 + 2.0 / (dim + 1.0)) * expected_norm
            )
            path_c = (1.0 - c_c) * path_c + h_sigma * math.sqrt(
                c_c * (2.0 - c_c) * mu_eff
            ) * weighted_step
            rank_one_vector = path_c
        else:
            path_c.fill(0.0)
            h_sigma = 1.0
            rank_one_vector = math.sqrt(mu_eff) * weighted_step

        one_rate = c_one if use_rank_one else 0.0
        mu_rate = c_mu if use_rank_mu else 0.0
        new_cov = (1.0 - one_rate - mu_rate) * old_cov
        if use_rank_one:
            path_correction = (
                (1.0 - h_sigma) * c_c * (2.0 - c_c) * old_cov
                if use_paths
                else 0.0
            )
            new_cov += one_rate * (
                rank_one_vector * rank_one_vector + path_correction
            )
        if use_rank_mu:
            new_cov += mu_rate * (weights @ (selected_steps * selected_steps))
        diag_cov = np.clip(new_cov, 1.0e-30, 1.0e30)

        stagnant_generations = 0 if archive_improved else stagnant_generations + 1
        generations_since_restart += 1
        condition = float(np.max(diag_cov) / np.min(diag_cov))
        should_restart = (
            restart_on_stagnation
            and "no_archive_improvement_5_generations" in active_triggers
            and stagnant_generations >= 5
        ) or (
            restart_on_sigma_floor
            and "sigma_at_floor" in active_triggers
            and sigma <= sigma_min * (1.0 + 1.0e-12)
        ) or (
            restart_on_condition
            and "covariance_condition_above_1000000" in active_triggers
            and condition > 1_000_000.0
        )

        if should_restart:
            if restart_distribution == "uniform_full_domain":
                mean = rng.uniform(lower, upper, size=dim)
            else:
                mean.fill(0.5 * (lower + upper))
            sigma = initial_sigma
            diag_cov.fill(1.0)
            path_c.fill(0.0)
            path_sigma.fill(0.0)
            stagnant_generations = 0
            generations_since_restart = 0

    return {"archive_q": archive_q, "archive_x": archive_x}
