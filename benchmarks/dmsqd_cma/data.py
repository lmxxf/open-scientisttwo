"""High-dimensional Quality-Diversity benchmark: Redundant Robotic Arm Repertoire & Anisotropic Control."""
import numpy as np


def evaluate_candidates(X, task):
    """Evaluate N x d candidate parameters -> qualities f in (0, 1] and 2D behavior descriptors in [-1, 1]^2."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    d = task["dim"]
    if X.shape[1] != d or not np.isfinite(X).all():
        raise ValueError("invalid candidate parameter dimension or nonfinite values")

    domain = task.get("domain", "kinematic_arm")
    if domain == "kinematic_arm":
        # Classical QD Redundant Planar Manipulator Repertoire (Cully et al. / Fontaine & Nikolaidis):
        # Joint angles in [-2.5, 2.5] scaled to angular range; forward kinematics maps joint cumulative sum to 2D end-effector workspace!
        Xc = np.clip(X, -2.5, 2.5)
        joint_angles = 0.65 * (Xc - task["opt_center"][None, :]) @ task["rot_Q"]
        cum_angles = np.cumsum(joint_angles, axis=1)
        link_lengths = task["link_lengths"][None, :]  # sums to 1.0
        ee_x = np.sum(link_lengths * np.cos(cum_angles), axis=1)
        ee_y = np.sum(link_lengths * np.sin(cum_angles), axis=1)
        descriptors = np.clip(np.stack([ee_x, ee_y], axis=1), -0.9999, 0.9999)

        # Quality maximizes minimum-jerk joint posture smoothness & anisotropic torque efficiency
        angle_diff = np.diff(joint_angles, axis=1)
        posture_roughness = np.mean(angle_diff ** 2, axis=1)
        torque_cost = np.sum(task["eig_weights"][None, :] * ((Xc - task["opt_center"][None, :]) ** 2), axis=1) / float(d)
        ripple = float(task["ripple_amp"]) * np.mean(1.0 - np.cos(2.0 * np.pi * joint_angles[:, :6]), axis=1)
        boundary_pen = 0.25 * np.mean(np.maximum(0.0, np.abs(X) - 2.5) ** 2, axis=1)
        qualities = np.exp(-0.90 * (0.55 * torque_cost + 0.45 * posture_roughness + ripple + boundary_pen))
        return qualities, descriptors

    Xc = np.clip(X, -2.5, 2.5)
    diff = Xc - task["opt_center"][None, :]
    z = diff @ task["rot_Q"]
    quad_loss = np.sum(task["eig_weights"][None, :] * (z ** 2), axis=1) / float(d)
    ripple = float(task["ripple_amp"]) * np.mean(1.0 - np.cos(2.0 * np.pi * z[:, :6]), axis=1)
    boundary_pen = 0.25 * np.mean(np.maximum(0.0, np.abs(X) - 2.5) ** 2, axis=1)
    qualities = np.exp(-0.92 * (quad_loss + ripple + boundary_pen))

    lin_b = Xc @ task["proj_B"]
    b0 = np.tanh(0.72 * lin_b[:, 0] + 0.22 * np.sin(lin_b[:, 1]))
    b1 = np.tanh(0.72 * lin_b[:, 1] - 0.22 * np.cos(lin_b[:, 0]))
    descriptors = np.stack([b0, b1], axis=1)
    return qualities, descriptors


def archive_cell_indices(descriptors, grid_size):
    clipped = np.clip(descriptors, -0.999999, 0.999999)
    scaled = (clipped + 1.0) * 0.5 * grid_size
    ij = np.floor(scaled).astype(int)
    return np.clip(ij[:, 0], 0, grid_size - 1), np.clip(ij[:, 1], 0, grid_size - 1)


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
    out = []
    for t_idx, (d, grid_sz, rip, rep, domain) in enumerate(configs):
        U, _ = np.linalg.qr(rng.normal(size=(d, d)))
        V_b, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        eigs = np.geomspace(0.35, 5.5 * (1.25 if extra else 1.0), d)
        center = rng.uniform(-0.85, 0.85, size=d)
        raw_links = np.geomspace(1.4, 0.6, d)
        links = raw_links / np.sum(raw_links)
        out.append({
            "task_id": t_idx,
            "name": f"{domain}_d{d}_rep{rep}",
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
        })
    return out
