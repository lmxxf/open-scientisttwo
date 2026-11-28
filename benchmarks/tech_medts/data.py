"""TeCh Medical Time-Series Benchmark (ICLR 2026 Oral, Yu et al., arXiv:2602.18473):
Subject-Independent Multi-Channel Electrophysiology (EEG/ECG) Classification across 5 Clinical Suites.

Models realistic centralized pacemaker rhythms, inter-lead conduction phase delays, cross-hemispheric coherence,
paroxysmal pathological spikes (QRS ectopy / spike-wave discharges), and electrode baseline wander/EMG artifacts
under strict subject-disjoint train/evaluation splits.
"""
import numpy as np

COHORT_SPECS = [
    ("apava_eeg_alzheimer", 2),       # Alpha-to-theta slowing + posterior-anterior coherence loss
    ("adftd_frontotemporal", 3),      # 3-class (HC / AD / FTD): inter-lead phase-lag reversal & frontal desynchronization
    ("tdbrain_asymmetry", 2),         # Hemispheric phase-quadrature coupling & beta burst modulation
    ("ptbxl_12lead_ecg", 3),          # Normal sinus vs bundle-branch conduction delay vs paroxysmal PVC ectopy
    ("epilepsy_spike_wave", 2),       # Transient 3Hz spike-and-wave bursts + high-frequency ripple
]


def _generate_cohort_trial(rng, cohort_name, label, subj_bias, subj_gain, C=12, T=96, extra_noise=1.0):
    t = np.linspace(0.0, 2.0 * np.pi * 3.0, T, endpoint=False)
    X = np.zeros((C, T), dtype=float)
    base_freq1 = 1.0 + rng.uniform(-0.06, 0.06)
    base_freq2 = 2.6 + rng.uniform(-0.10, 0.10)
    lead_pos = np.linspace(0.0, np.pi, C)

    if cohort_name == "apava_eeg_alzheimer":
        # Bipolar montage (+/- alternating dipole polarity cancels naive channel average!)
        # Class 0 (Healthy): coherent anterior-posterior phase gradient + moderate alpha
        # Class 1 (AD): slowed theta shift + posterior quadrature phase lag
        amp_low = 0.78 if label == 0 else 0.96
        amp_high = 0.96 if label == 0 else 0.78
        p0 = rng.uniform(0, 2 * np.pi)
        for c in range(C):
            pol = 1.0 if c % 2 == 0 else -1.0
            lag = (0.18 * lead_pos[c]) if label == 0 else (1.55 * (c >= C // 2) + rng.normal(0.0, 0.55))
            X[c] = pol * (amp_low * np.sin(base_freq1 * t + p0 + lag) + amp_high * np.cos(base_freq2 * t + 0.5 * p0 - lag))

    elif cohort_name == "adftd_frontotemporal":
        # Identical per-channel power spectrum AND bipolar cancellation across 3 classes!
        # Distinguished strictly by inter-lead cross-spectral phase-lag topology!
        p0 = rng.uniform(0, 2 * np.pi)
        for c in range(C):
            pol = 1.0 if c % 2 == 0 else -1.0
            if label == 0:    # Healthy synchronous zero-lag
                lag = 0.12 * lead_pos[c]
            elif label == 1:  # AD: posterior +pi/2 quadrature lag relative to frontal leads
                lag = (1.52 if c >= C // 2 else 0.0) + 0.12 * lead_pos[c]
            else:             # FTD: posterior -pi/2 opposite quadrature lag + frontal slow phase twist
                lag = (-1.52 if c >= C // 2 else 0.45 * (c % 3)) + 0.12 * lead_pos[c]
            X[c] = pol * (0.90 * np.sin(base_freq1 * t + p0 + lag) + 0.72 * np.sin(base_freq2 * t + 1.3 * p0 + lag))

    elif cohort_name == "tdbrain_asymmetry":
        # Inter-hemispheric quadrature phase-lag + envelope anti-correlation (bipolar zero-sum across leads)
        p0 = rng.uniform(0, 2 * np.pi)
        for c in range(C):
            left = (c < C // 2)
            pol = 1.0 if left else -1.0
            shift = 0.0 if left else (0.15 if label == 0 else 1.57)
            env = 1.0 + 0.38 * np.cos(0.65 * t + (0.0 if (label == 0 or left) else np.pi))
            X[c] = pol * env * (0.82 * np.sin(2.1 * t + p0 + shift) + 0.55 * np.cos(3.8 * t - p0))

    elif cohort_name == "ptbxl_12lead_ecg":
        # Balanced zero-sum 12-lead precordial dipole polarity!
        lead_sign = np.array([-1.0, -0.8, -0.5, 0.5, 0.8, 1.0, -1.0, -0.7, -0.4, 0.4, 0.7, 1.0])[:C]
        beat_centers = [18 + int(rng.integers(-3, 4)), 48 + int(rng.integers(-3, 4)), 78 + int(rng.integers(-3, 4))]
        idx_t = np.arange(T, dtype=float)
        for bc in beat_centers:
            for c in range(C):
                delay = (3.8 * (c / float(C))) if label == 1 else (0.3 * (c / float(C)))
                width = 2.4 if label == 1 else 1.6
                qrs = 1.45 * lead_sign[c] * np.exp(-0.5 * ((idx_t - (bc + delay)) / width) ** 2)
                t_wave = 0.48 * lead_sign[c] * np.exp(-0.5 * ((idx_t - (bc + 9.0 + 0.5 * delay)) / 4.0) ** 2)
                X[c] += qrs + (t_wave if label != 1 else -0.55 * t_wave)
        if label == 2:
            ect_t = int(rng.integers(24, 72))
            for c in range(C):
                X[c] += -2.1 * lead_sign[c] * np.exp(-0.5 * ((idx_t - ect_t) / 1.8) ** 2)

    else:  # epilepsy_spike_wave
        p0 = rng.uniform(0, 2 * np.pi)
        for c in range(C):
            sgn = 1.0 if c % 2 == 0 else -1.0
            X[c] = 0.82 * sgn * np.sin(1.4 * t + p0 + 0.2 * lead_pos[c])
        if label == 1:
            burst_start = int(rng.integers(14, T - 22))
            idx_t = np.arange(T, dtype=float)
            win = np.exp(-0.5 * ((idx_t - (burst_start + 7.0)) / 3.2) ** 2)
            spike = np.sin(5.8 * t) + 0.85 * np.cos(11.5 * t)
            for c in range(C):
                sgn = 1.0 if c % 2 == 0 else -1.0
                X[c] += 1.65 * sgn * win * spike

    # Add realistic subject-specific gain/baseline wander + EMG noise
    drift = subj_bias[:, None] * np.sin(0.35 * t + rng.uniform(0, 2 * np.pi))[None, :]
    noise = rng.normal(0.0, 0.78 * extra_noise, size=(C, T))
    X_obs = subj_gain[:, None] * X + drift + noise
    return X_obs


def _build_cohort(rng, cohort_name, n_classes, n_train_subj, n_eval_subj, trials_per_subj, extra_noise):
    C, T = 12, 96
    X_tr, y_tr, s_tr = [], [], []
    for s_i in range(n_train_subj):
        s_gain = rng.uniform(0.75, 1.30, size=C)
        s_bias = rng.normal(0.0, 0.22, size=C)
        for tr_j in range(trials_per_subj):
            lbl = (s_i + tr_j) % n_classes
            X_tr.append(_generate_cohort_trial(rng, cohort_name, lbl, s_bias, s_gain, C, T, extra_noise))
            y_tr.append(lbl); s_tr.append(s_i)

    X_ev, y_ev, s_ev = [], [], []
    for s_i in range(n_eval_subj):
        s_gain = rng.uniform(0.70, 1.35, size=C)
        s_bias = rng.normal(0.0, 0.26, size=C)
        for tr_j in range(trials_per_subj):
            lbl = (s_i + tr_j) % n_classes
            X_ev.append(_generate_cohort_trial(rng, cohort_name, lbl, s_bias, s_gain, C, T, extra_noise))
            y_ev.append(lbl); s_ev.append(1000 + s_i)

    return {
        "num_classes": n_classes,
        "num_channels": C,
        "seq_len": T,
        "X_train": np.array(X_tr, dtype=float),
        "y_train": np.array(y_tr, dtype=int),
        "subject_train": np.array(s_tr, dtype=int),
        "X_eval": np.array(X_ev, dtype=float),
        "subject_eval": np.array(s_ev, dtype=int),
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
