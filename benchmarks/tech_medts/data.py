"""Subject-independent multi-channel medical time-series classification benchmark."""
import numpy as np

COHORT_SPECS = [
    ("apava_eeg_alzheimer", 2),
    ("adftd_frontotemporal", 3),
    ("tdbrain_asymmetry", 2),
    ("ptbxl_12lead_ecg", 3),
    ("epilepsy_spike_wave", 2),
]

_LEAD_COUPLING = {
    "apava_eeg_alzheimer": np.array([0.95, 0.78, 1.12, -0.35, 0.68, 1.05, 0.52, -0.42, 0.88, 0.62, -0.25, 0.84]),
    "adftd_frontotemporal": np.array([1.02, 0.84, -0.38, 0.76, 1.15, 0.58, 0.90, -0.46, 0.66, 0.94, -0.30, 0.72]),
    "tdbrain_asymmetry": np.array([0.92, 1.08, 0.64, -0.32, 0.80, 0.96, 0.74, -0.44, 1.04, 0.54, -0.28, 0.86]),
    "ptbxl_12lead_ecg": np.array([-0.48, 0.82, 0.96, -0.36, 0.74, 1.14, 0.44, 0.88, 1.08, 0.92, 0.68, 0.56]),
    "epilepsy_spike_wave": np.array([0.88, 0.64, 1.10, -0.40, 0.76, 0.98, 0.52, -0.34, 1.02, 0.70, -0.22, 0.90]),
}


def _generate_cohort_trial(rng, cohort_name, label, subj_bias, subj_gain, subj_freq_shift, C=12, T=96, extra_noise=1.0):
    t = np.linspace(0.0, 2.0 * np.pi * 3.0, T, endpoint=False)
    X = np.zeros((C, T), dtype=float)
    lead_pos = np.linspace(0.0, np.pi, C)
    coupling = _LEAD_COUPLING[cohort_name][:C]

    if cohort_name == "apava_eeg_alzheimer":
        f_slow = (1.01 if label == 0 else 0.96) + subj_freq_shift + rng.uniform(-0.09, 0.09)
        f_fast = (2.64 if label == 0 else 2.55) + 1.4 * subj_freq_shift + rng.uniform(-0.14, 0.14)
        amp_slow = 0.82 if label == 0 else 0.90
        amp_fast = 0.90 if label == 0 else 0.82
        p0 = rng.uniform(0.0, 2.0 * np.pi)
        for c in range(C):
            lag = (0.18 * lead_pos[c]) if label == 0 else (1.55 * (c >= C // 2) + 0.18 * lead_pos[c] + rng.normal(0.0, 0.32))
            post_scale = 1.0 if label == 0 else (0.91 if c >= C // 2 else 1.07)
            wave = amp_slow * np.sin(f_slow * t + p0 + lag) + amp_fast * np.cos(f_fast * t + 0.5 * p0 - 0.7 * lag)
            X[c] = coupling[c] * post_scale * wave

    elif cohort_name == "adftd_frontotemporal":
        p0 = rng.uniform(0.0, 2.0 * np.pi)
        f1 = (1.02 if label == 0 else (0.95 if label == 1 else 1.08)) + subj_freq_shift + rng.uniform(-0.08, 0.08)
        f2 = (2.65 if label == 0 else (2.54 if label == 1 else 2.76)) + 1.3 * subj_freq_shift + rng.uniform(-0.12, 0.12)
        a1 = 0.86 if label == 0 else (0.96 if label == 1 else 0.80)
        a2 = 0.84 if label == 0 else (0.74 if label == 1 else 0.92)
        for c in range(C):
            if label == 0:
                lag = 0.14 * lead_pos[c]
                regional = 1.0
            elif label == 1:
                lag = (1.55 if c >= C // 2 else 0.0) + 0.14 * lead_pos[c]
                regional = 1.14 if c >= C // 2 else 0.90
            else:
                lag = (-1.55 if c < C // 2 else 0.25) + 0.14 * lead_pos[c]
                regional = 1.16 if c < C // 2 else 0.88
            wave = a1 * np.sin(f1 * t + p0 + lag) + a2 * np.sin(f2 * t + 1.3 * p0 + 0.8 * lag)
            X[c] = coupling[c] * regional * wave

    elif cohort_name == "tdbrain_asymmetry":
        p0 = rng.uniform(0.0, 2.0 * np.pi)
        f_beta = (3.73 if label == 0 else 3.81) + 1.5 * subj_freq_shift + rng.uniform(-0.15, 0.15)
        beta_amp = 0.61 if label == 0 else 0.67
        for c in range(C):
            left = c < C // 2
            shift = 0.0 if left else (0.15 if label == 0 else 1.56)
            hemi_gain = 1.0 if label == 0 else (1.09 if left else 0.91)
            env = 1.0 + 0.38 * np.cos(0.68 * t + (0.0 if (label == 0 or left) else 2.85))
            wave = 0.82 * np.sin((2.05 + subj_freq_shift) * t + p0 + shift) + beta_amp * np.cos(f_beta * t - p0 + 0.6 * shift)
            X[c] = coupling[c] * hemi_gain * env * wave

    elif cohort_name == "ptbxl_12lead_ecg":
        beat_centers = [18 + int(rng.integers(-3, 4)), 48 + int(rng.integers(-3, 4)), 78 + int(rng.integers(-3, 4))]
        idx_t = np.arange(T, dtype=float)
        for bc in beat_centers:
            for c in range(C):
                delay = (3.8 * (c / float(C))) if label == 1 else (0.35 * (c / float(C)))
                width = 2.5 if label == 1 else 1.65
                qrs = 1.42 * coupling[c] * np.exp(-0.5 * ((idx_t - (bc + delay)) / width) ** 2)
                t_sign = -0.50 if label == 1 else 1.0
                t_wave = 0.50 * t_sign * coupling[c] * np.exp(-0.5 * ((idx_t - (bc + 9.0 + 0.5 * delay)) / 4.2) ** 2)
                X[c] += qrs + t_wave
        if label == 2:
            ect_t = int(rng.integers(24, 72))
            for c in range(C):
                ect_gain = coupling[c] * (1.28 if c >= 6 else -0.82)
                X[c] += 1.90 * ect_gain * np.exp(-0.5 * ((idx_t - ect_t) / 1.9) ** 2)

    else:
        p0 = rng.uniform(0.0, 2.0 * np.pi)
        bg_freq = 1.45 + subj_freq_shift + rng.uniform(-0.08, 0.08)
        for c in range(C):
            X[c] = 0.82 * coupling[c] * np.sin(bg_freq * t + p0 + 0.18 * lead_pos[c])
        if label == 1:
            burst_start = int(rng.integers(14, T - 22))
            idx_t = np.arange(T, dtype=float)
            win = np.exp(-0.5 * ((idx_t - (burst_start + 7.0)) / 3.2) ** 2)
            spike = np.sin(5.6 * t) + 0.78 * np.cos(11.2 * t)
            for c in range(C):
                focal = 1.32 if c < 7 else -0.45
                X[c] += 1.38 * coupling[c] * focal * win * spike

    drift = subj_bias[:, None] * np.sin(0.35 * t + rng.uniform(0.0, 2.0 * np.pi))[None, :]
    ar_noise = rng.normal(0.0, 1.05 * extra_noise, size=(C, T))
    for i in range(1, T):
        ar_noise[:, i] = 0.35 * ar_noise[:, i - 1] + 0.93 * ar_noise[:, i]
    X_obs = subj_gain[:, None] * X + drift + ar_noise
    return X_obs


def _build_cohort(rng, cohort_name, n_classes, n_train_subj, n_eval_subj, trials_per_subj, extra_noise):
    C, T = 12, 96
    X_tr, y_tr = [], []
    for s_i in range(n_train_subj):
        s_gain = rng.uniform(0.72, 1.32, size=C)
        s_bias = rng.normal(0.0, 0.26, size=C)
        s_fshift = float(rng.uniform(-0.16, 0.16))
        for tr_j in range(trials_per_subj):
            lbl = (s_i + tr_j) % n_classes
            X_tr.append(_generate_cohort_trial(rng, cohort_name, lbl, s_bias, s_gain, s_fshift, C, T, extra_noise))
            y_tr.append(lbl)

    X_ev, y_ev = [], []
    for s_i in range(n_eval_subj):
        s_gain = rng.uniform(0.68, 1.36, size=C)
        s_bias = rng.normal(0.0, 0.30, size=C)
        s_fshift = float(rng.uniform(-0.18, 0.18))
        for tr_j in range(trials_per_subj):
            lbl = (s_i + tr_j) % n_classes
            X_ev.append(_generate_cohort_trial(rng, cohort_name, lbl, s_bias, s_gain, s_fshift, C, T, extra_noise))
            y_ev.append(lbl)

    return {
        "num_classes": int(n_classes),
        "X_train": np.array(X_tr, dtype=float),
        "y_train": np.array(y_tr, dtype=int),
        "X_eval": np.array(X_ev, dtype=float),
    }, np.array(y_ev, dtype=int)


def dataset(mode="full", split="validation", extra=False):
    seed_base = (930 if split == "validation" else 1630) + (9000 if extra else 0)
    rng = np.random.default_rng(seed_base)
    n_tr_subj = 10 if mode == "subset" else 20
    n_ev_subj = 6 if mode == "subset" else 12
    trials_ps = 4 if mode == "subset" else 5
    extra_noise = 1.22 if extra else 1.0

    public_cohorts = {}
    eval_labels = {}
    cohorts_to_run = COHORT_SPECS[:3] if mode == "subset" else COHORT_SPECS
    for c_name, n_cls in cohorts_to_run:
        pub, y_ev = _build_cohort(rng, c_name, n_cls, n_tr_subj, n_ev_subj, trials_ps, extra_noise)
        public_cohorts[c_name] = pub
        eval_labels[c_name] = y_ev

    return {"cohorts": public_cohorts}, eval_labels
