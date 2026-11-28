"""RALI Benchmark (ICLR 2026 Oral, Zhao et al., arXiv:2510.11369):
Cross-Domain Image Quality Assessment via Content-Disentangled & Region-Aware Representation Alignment.

Generates 2D spatial natural-scene synthetic images (16x16 patch grids over 64x64 pixel luminance/chrominance fields)
across 5 semantic scene categories and 7 distortion datasets (1 source training dataset + 6 zero-shot cross-domain
distortion benchmarks: motion blur, JPEG block quantization, low-light Poisson shot noise, highlight overexposure clipping,
chromatic contrast haze, and spatially localized mixed degradation), extracting multi-scale patch visual features,
global CLS features, and RL-distilled ordered text quality anchors.
"""
import numpy as np

SCENE_NAMES = ["portrait_smooth", "architectural_edges", "night_high_contrast", "foliage_texture", "document_strokes"]
DATASET_SPECS = [
    ("koniq_source_mix", "source"),
    ("spaq_motion_blur", "zero_shot"),
    ("jpeg_block_artifact", "zero_shot"),
    ("night_shot_noise", "zero_shot"),
    ("hdr_overexposure_clip", "zero_shot"),
    ("color_haze_shift", "zero_shot"),
    ("local_patch_degradation", "zero_shot"),
]


def _render_base_scene(rng, scene_id):
    """Synthesize a clean 32x32 luminance + chrominance natural scene with distinct semantic structure."""
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
    phase = rng.uniform(0.0, 2.0 * np.pi, size=3)
    if scene_id == 0:  # Smooth portrait-like radial profile + soft shading
        r2 = (xx - rng.uniform(-0.2, 0.2)) ** 2 + 1.3 * (yy - rng.uniform(-0.2, 0.2)) ** 2
        img = 0.65 * np.exp(-2.2 * r2) + 0.20 * np.cos(2.5 * xx + phase[0])
    elif scene_id == 1:  # Sharp architectural horizontal/vertical step edges
        freq = rng.uniform(3.5, 5.5)
        img = 0.45 * np.sign(np.sin(freq * xx + phase[0])) * 0.5 + 0.45 * np.sign(np.cos(freq * yy + phase[1])) * 0.5 + 0.5
    elif scene_id == 2:  # Night scene: dark background with bright point sources
        img = 0.12 + 0.06 * np.sin(3.0 * xx * yy + phase[0])
        for _ in range(4):
            cx, cy = rng.uniform(-0.7, 0.7, size=2)
            img += 0.55 * np.exp(-18.0 * ((xx - cx) ** 2 + (yy - cy) ** 2))
    elif scene_id == 3:  # High-frequency foliage multi-scale texture
        img = (0.5 + 0.22 * np.sin(9.0 * xx + 7.0 * yy + phase[0])
               + 0.18 * np.cos(13.0 * xx - 5.0 * yy + phase[1])
               + 0.12 * np.sin(17.0 * yy + phase[2]))
    else:  # High-contrast document/stroke stripes
        img = 0.85 - 0.65 * (np.abs(np.sin(11.0 * yy + phase[0])) > 0.72).astype(float) * (np.abs(np.cos(6.0 * xx + phase[1])) > 0.35).astype(float)
    chroma = 0.5 + 0.25 * np.sin(2.0 * xx - 1.5 * yy + phase[2] + 0.7 * scene_id)
    return np.clip(img, 0.02, 0.98), np.clip(chroma, 0.02, 0.98)


def _apply_distortion(rng, lum, chroma, dist_name, severity):
    """Apply physical 2D image degradation on 4x4=16 spatial regions (each 8x8 pixels) and compute region quality scores."""
    H, W = lum.shape
    deg = lum.copy()
    deg_c = chroma.copy()
    # Spatially varying severity map over 4x4 patches
    patch_weights = rng.uniform(0.55, 1.15, size=(4, 4))
    worst_r, worst_c = int(rng.integers(0, 4)), int(rng.integers(0, 4))
    patch_weights[worst_r, worst_c] = 1.85 if dist_name == "local_patch_degradation" else 1.45
    sev_map = np.repeat(np.repeat(patch_weights, 8, axis=0), 8, axis=1) * severity

    if dist_name == "koniq_source_mix":
        blur = 0.25 * (np.roll(deg, 1, axis=0) + np.roll(deg, -1, axis=0) + np.roll(deg, 1, axis=1) + np.roll(deg, -1, axis=1))
        alpha_b = np.clip(0.55 * sev_map, 0.0, 0.92)
        deg = (1.0 - alpha_b) * deg + alpha_b * blur + rng.normal(0.0, 0.09, size=(H, W)) * sev_map
    elif dist_name == "spaq_motion_blur":
        blurred = sum(np.roll(deg, shift, axis=1) for shift in (-2, -1, 0, 1, 2)) / 5.0
        alpha_b = np.clip(0.75 * sev_map, 0.0, 0.98)
        deg = (1.0 - alpha_b) * deg + alpha_b * blurred
    elif dist_name == "jpeg_block_artifact":
        # 4x4 block averaging + quantization steps
        blocks = deg.reshape(8, 4, 8, 4).mean(axis=(1, 3), keepdims=True)
        block_img = np.broadcast_to(blocks, (8, 4, 8, 4)).reshape(H, W)
        q_step = np.maximum(0.02, 0.22 * sev_map)
        quant = np.round(deg / q_step) * q_step
        alpha_q = np.clip(0.60 * sev_map, 0.0, 0.95)
        deg = (1.0 - alpha_q) * quant + alpha_q * block_img
    elif dist_name == "night_shot_noise":
        shot = rng.normal(0.0, 1.0, size=(H, W)) * np.sqrt(np.maximum(deg, 0.05)) * 0.22 * sev_map
        deg = deg * (1.0 - 0.18 * sev_map) + shot
        deg_c = deg_c + rng.normal(0.0, 0.14, size=(H, W)) * sev_map
    elif dist_name == "hdr_overexposure_clip":
        gain = 1.0 + 0.85 * sev_map
        deg = np.minimum(0.96, deg * gain)
        deg = np.where(deg >= 0.94, 0.96, deg)
    elif dist_name == "color_haze_shift":
        deg = (1.0 - 0.55 * sev_map) * deg + 0.55 * sev_map * 0.62
        deg_c = np.clip(deg_c + 0.28 * sev_map, 0.0, 1.0)
    else:  # local_patch_degradation: concentrated localized corruption + mild background noise
        blur2 = 0.5 * (np.roll(deg, 2, axis=0) + np.roll(deg, -2, axis=1))
        mask_loc = (sev_map > 1.1 * severity).astype(float)
        deg = deg * (1.0 - 0.8 * mask_loc) + blur2 * (0.8 * mask_loc) + rng.normal(0.0, 0.11, size=(H, W)) * sev_map

    deg = np.clip(deg, 0.0, 1.0)
    deg_c = np.clip(deg_c, 0.0, 1.0)

    # Compute 16 patch perceptual degradation costs (combining SSIM-like structural loss, HF gradient loss, and chroma shift)
    patch_deg = np.zeros(16, dtype=float)
    gx_ref = np.diff(lum, axis=1, prepend=lum[:, :1]); gy_ref = np.diff(lum, axis=0, prepend=lum[:1, :])
    gx_deg = np.diff(deg, axis=1, prepend=deg[:, :1]); gy_deg = np.diff(deg, axis=0, prepend=deg[:1, :])
    grad_ref = np.hypot(gx_ref, gy_ref); grad_deg = np.hypot(gx_deg, gy_deg)

    for pr in range(4):
        for pc in range(4):
            sl = (slice(8 * pr, 8 * (pr + 1)), slice(8 * pc, 8 * (pc + 1)))
            mse_l = float(np.mean((deg[sl] - lum[sl]) ** 2))
            mse_g = float(np.mean((grad_deg[sl] - grad_ref[sl]) ** 2))
            mse_c = float(np.mean((deg_c[sl] - chroma[sl]) ** 2))
            patch_deg[4 * pr + pc] = np.sqrt(1.8 * mse_l + 2.4 * mse_g + 0.9 * mse_c)

    worst_idx = int(np.argmax(patch_deg))
    # Human MOS exhibits spatial Minkowski / worst-region pooling (60% mean + 40% top-3 worst patches)
    top3_worst = float(np.mean(np.sort(patch_deg)[-3:]))
    agg_deg = 0.58 * float(np.mean(patch_deg)) + 0.42 * top3_worst
    mos = float(np.clip(np.exp(-3.1 * agg_deg), 0.02, 0.99))
    patch_quality = np.clip(np.exp(-3.1 * patch_deg), 0.02, 0.99)
    return deg, deg_c, mos, patch_quality, worst_idx


def _extract_visual_backbone_tokens(deg, deg_c, scene_id, W_proj_scene, W_proj_qual):
    """Simulate a frozen Vision Encoder (ViT) producing P=16 patch embeddings (d_v=36) + 1 global CLS token.
    Critically, raw ViT embeddings heavily entangle scene semantics (75% variance) with low-level quality cues (25% variance)!
    """
    gx = np.diff(deg, axis=1, prepend=deg[:, :1])
    gy = np.diff(deg, axis=0, prepend=deg[:1, :])
    lap = np.roll(deg, 1, 0) + np.roll(deg, -1, 0) + np.roll(deg, 1, 1) + np.roll(deg, -1, 1) - 4.0 * deg
    grad_mag = np.hypot(gx, gy)

    raw_stats = np.zeros((16, 12), dtype=float)
    for pr in range(4):
        for pc in range(4):
            sl = (slice(8 * pr, 8 * (pr + 1)), slice(8 * pc, 8 * (pc + 1)))
            p_l = deg[sl]; p_g = grad_mag[sl]; p_lap = lap[sl]; p_c = deg_c[sl]
            # Block boundary discontinuity vs interior gradient (JPEG indicator)
            b_jump = float(np.mean(np.abs(np.diff(p_l, axis=1)[:, 3::4]))) if p_l.shape[1] >= 4 else 0.0
            i_jump = float(np.mean(np.abs(np.diff(p_l, axis=1)))) + 1e-6
            clip_frac = float(np.mean((p_l > 0.93) | (p_l < 0.03)))
            spec_hf = float(np.mean(np.abs(np.fft.rfft2(p_l - np.mean(p_l)))[2:, 1:]))
            raw_stats[4 * pr + pc] = [
                float(np.mean(p_l)),
                float(np.std(p_l)),
                float(np.mean(p_g)),
                float(np.std(p_g)),
                float(np.mean(np.abs(p_lap))),
                float(np.percentile( np.abs(p_lap), 90 )),
                b_jump / i_jump,
                clip_frac,
                spec_hf,
                float(np.mean(p_c)),
                float(np.std(p_c)),
                float(np.mean(p_g ** 2) / (np.var(p_l) + 1e-4)),
            ]

    scene_vec = W_proj_scene[scene_id]  # d_v=36 strong semantic content confounder!
    patch_tokens = raw_stats @ W_proj_qual + 1.35 * scene_vec[None, :]
    # Global CLS token averages patches with a semantic bias (diluting localized worst-patch artifacts!)
    cls_token = 0.80 * np.mean(patch_tokens, axis=0) + 0.55 * scene_vec
    return cls_token, patch_tokens


def dataset(mode="full", split="validation", extra=False):
    seed_base = (820 if split == "validation" else 1420) + (8000 if extra else 0)
    rng = np.random.default_rng(seed_base)
    d_v = 36
    d_text = 24
    n_anchors = 5  # Ordered RL-reasoning quality levels: [Bad, Poor, Fair, Good, Excellent]

    # Shared frozen backbone projection matrices (must share same latent space across train & zero-shot test!)
    rng_shared = np.random.default_rng(202601 + (99 if extra else 0))
    W_proj_scene = rng_shared.normal(0.0, 0.85, size=(len(SCENE_NAMES), d_v))
    W_proj_qual = rng_shared.normal(0.0, 0.70, size=(12, d_v))
    # RL-distilled text quality anchor embeddings in R^{n_anchors x d_text} along a smooth quality manifold
    anchor_levels = np.linspace(0.1, 0.9, n_anchors)
    U_t, _ = np.linalg.qr(rng_shared.normal(size=(d_text, 4)))
    T_anchors = np.column_stack([
        anchor_levels,
        anchor_levels ** 2,
        np.cos(np.pi * anchor_levels),
        np.sin(np.pi * anchor_levels),
    ]) @ U_t.T

    n_train = 90 if mode == "subset" else 240
    n_per_eval = 35 if mode == "subset" else 80

    # Source training split: ONLY 'koniq_source_mix' (with scene labels & patch/global supervision available for representation learning!)
    train_cls, train_patches, train_mos, train_scene, train_patch_q = [], [], [], [], []
    for i in range(n_train):
        sc = i % len(SCENE_NAMES)
        sev = float(rng.uniform(0.08, 1.15))
        lum, chr_c = _render_base_scene(rng, sc)
        deg, deg_c, mos, pq, _ = _apply_distortion(rng, lum, chr_c, "koniq_source_mix", sev)
        c_tok, p_tok = _extract_visual_backbone_tokens(deg, deg_c, sc, W_proj_scene, W_proj_qual)
        train_cls.append(c_tok); train_patches.append(p_tok)
        train_mos.append(mos); train_scene.append(sc); train_patch_q.append(pq)

    eval_suites = {}
    for d_name, kind in DATASET_SPECS:
        s_cls, s_patches, s_mos, s_scene, s_worst = [], [], [], [], []
        for j in range(n_per_eval):
            sc = j % len(SCENE_NAMES)
            sev = float(rng.uniform(0.10, 1.25 * (1.15 if extra else 1.0)))
            lum, chr_c = _render_base_scene(rng, sc)
            deg, deg_c, mos, _, w_idx = _apply_distortion(rng, lum, chr_c, d_name, sev)
            c_tok, p_tok = _extract_visual_backbone_tokens(deg, deg_c, sc, W_proj_scene, W_proj_qual)
            s_cls.append(c_tok); s_patches.append(p_tok)
            s_mos.append(mos); s_scene.append(sc); s_worst.append(w_idx)
        eval_suites[d_name] = {
            "kind": kind,
            "cls_tokens": np.array(s_cls, dtype=float),
            "patch_tokens": np.array(s_patches, dtype=float),
            "mos_true": np.array(s_mos, dtype=float),
            "scene_true": np.array(s_scene, dtype=int),
            "worst_patch_true": np.array(s_worst, dtype=int),
        }

    # Public interface passed to model.run_rali_iqa(public_bundle, config) hides eval ground truth!
    public_eval = {
        k: {"kind": v["kind"], "cls_tokens": v["cls_tokens"].copy(), "patch_tokens": v["patch_tokens"].copy()}
        for k, v in eval_suites.items()
    }
    public_bundle = {
        "d_v": d_v,
        "d_text": d_text,
        "text_anchors": T_anchors,
        "anchor_scores": anchor_levels,
        "num_scenes": len(SCENE_NAMES),
        "train": {
            "cls_tokens": np.array(train_cls, dtype=float),
            "patch_tokens": np.array(train_patches, dtype=float),
            "mos": np.array(train_mos, dtype=float),
            "scene_id": np.array(train_scene, dtype=int),
            "patch_quality_proxy": np.array(train_patch_q, dtype=float),
        },
        "eval_datasets": public_eval,
    }
    return public_bundle, eval_suites
