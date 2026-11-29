"""Quality-Diversity black-box optimization benchmark tasks."""
import numpy as np


def evaluate_oracle(X, oracle):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != oracle["dim"] or not np.isfinite(X).all():
        raise ValueError("invalid candidate array shape or nonfinite values")

    d = oracle["dim"]
    Xc = np.clip(X, -2.5, 2.5)
    if oracle["domain"] == "kinematic_arm":
        joint_angles = 0.65 * (Xc - oracle["opt_center"][None, :]) @ oracle["rot_Q"]
        cum_angles = np.cumsum(joint_angles, axis=1)
        link_lengths = oracle["link_lengths"][None, :]
        ee_x = np.sum(link_lengths * np.cos(cum_angles), axis=1)
        ee_y = np.sum(link_lengths * np.sin(cum_angles), axis=1)
        descriptors = np.clip(np.stack([ee_x, ee_y], axis=1), -0.9999, 0.9999)

        angle_diff = np.diff(joint_angles, axis=1)
        posture_roughness = np.mean(angle_diff ** 2, axis=1)
        torque_cost = np.sum(oracle["eig_weights"][None, :] * ((Xc - oracle["opt_center"][None, :]) ** 2), axis=1) / float(d)
        ripple = float(oracle["ripple_amp"]) * np.mean(1.0 - np.cos(2.0 * np.pi * joint_angles[:, :6]), axis=1)
        boundary_pen = 0.25 * np.mean(np.maximum(0.0, np.abs(X) - 2.5) ** 2, axis=1)
        qualities = np.exp(-0.90 * (0.55 * torque_cost + 0.45 * posture_roughness + ripple + boundary_pen))
        return qualities.copy(), descriptors.copy()

    diff = Xc - oracle["opt_center"][None, :]
    z = diff @ oracle["rot_Q"]
    quad_loss = np.sum(oracle["eig_weights"][None, :] * (z ** 2), axis=1) / float(d)
    ripple = float(oracle["ripple_amp"]) * np.mean(1.0 - np.cos(2.0 * np.pi * z[:, :6]), axis=1)
    boundary_pen = 0.25 * np.mean(np.maximum(0.0, np.abs(X) - 2.5) ** 2, axis=1)
    qualities = np.exp(-0.92 * (quad_loss + ripple + boundary_pen))

    lin_b = Xc @ oracle["proj_B"]
    b0 = np.tanh(0.72 * lin_b[:, 0] + 0.22 * np.sin(lin_b[:, 1]))
    b1 = np.tanh(0.72 * lin_b[:, 1] - 0.22 * np.cos(lin_b[:, 0]))
    descriptors = np.stack([b0, b1], axis=1)
    return qualities.copy(), descriptors.copy()


def make_public_task(oracle):
    budget = int(oracle["budget_generations"]) * int(oracle["batch_size"])
    dim = int(oracle["dim"])
    used = [0]

    def evaluate_fn(X):
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != dim or not np.isfinite(arr).all():
            raise ValueError("X must be a finite 2D array of shape (N, dim)")
        used[0] += int(arr.shape[0])
        if used[0] > budget:
            raise RuntimeError("evaluation budget exceeded")
        return evaluate_oracle(arr, oracle)

    return {
        "task_id": int(oracle["task_id"]),
        "dim": dim,
        "grid_size": int(oracle["grid_size"]),
        "budget_generations": int(oracle["budget_generations"]),
        "batch_size": int(oracle["batch_size"]),
        "seed": int(oracle["seed"]),
        "lower_bound": -2.5,
        "upper_bound": 2.5,
        "evaluate_fn": evaluate_fn,
    }


def tasks(mode="full", split="validation", extra=False):
    seed_base = (710 if split == "validation" else 1120) + (7000 if extra else 0)
    rng = np.random.default_rng(seed_base)
    if mode == "subset":
        configs = [
            (24, 12, 0.14, 0, "kinematic_arm"),
            (36, 12, 0.14, 1, "anisotropic_rastrigin"),
            (48, 12, 0.14, 2, "kinematic_arm"),
            (64, 12, 0.14, 3, "anisotropic_rastrigin"),
        ]
    else:
        configs = [
            (d, 14, 0.16, rep, "kinematic_arm" if rep % 2 == 0 else "anisotropic_rastrigin")
            for d in (24, 36, 48, 64) for rep in range(4)
        ]
    pairs = []
    for t_idx, (d, grid_sz, rip, rep, domain) in enumerate(configs):
        U, _ = np.linalg.qr(rng.normal(size=(d, d)))
        V_b, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        eigs = np.geomspace(0.35, 5.5 * (1.25 if extra else 1.0), d)
        center = rng.uniform(-0.85, 0.85, size=d)
        raw_links = np.geomspace(1.4, 0.6, d)
        links = raw_links / np.sum(raw_links)
        oracle = {
            "task_id": t_idx,
            "domain": domain,
            "dim": d,
            "replicate": rep,
            "grid_size": grid_sz,
            "budget_generations": 22 if mode == "subset" else 34,
            "batch_size": 28,
            "ripple_amp": rip,
            "rot_Q": U,
            "proj_B": V_b * np.sqrt(d / 2.6),
            "eig_weights": eigs,
            "link_lengths": links,
            "opt_center": center,
            "seed": int(seed_base + t_idx * 37),
        }
        pairs.append((make_public_task(oracle), oracle))
    return pairs
