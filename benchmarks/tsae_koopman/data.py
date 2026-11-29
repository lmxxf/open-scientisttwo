"""Temporal Sparse Autoencoder (T-SAE) benchmark over multi-domain sequential representations."""
import numpy as np

_DOMAIN_CORPUS = {
    0: [
        "Planetary transit photometry records periodic stellar flux dips as exoplanets cross the host star disk during orbital conjunction.",
        "Spectroscopic Doppler radial velocity curves measure orbital eccentricity and barycentric reflex motion across multi-planet systems.",
        "Adaptive optics coronagraphy suppresses stellar diffraction rings to resolve thermal emission from young gas giant atmospheres.",
        "Millimeter interferometry maps protoplanetary dust continuum rings and molecular gas kinematics within circumstellar disks.",
    ],
    1: [
        "Sonata allegro exposition introduces contrasting primary and secondary thematic groups linked by a modulating chromatic bridge passage.",
        "Symphonic development fragments the principal motif through contrapuntal inversion, sequential stretto, and brass pedal tension.",
        "Recapitulation resolves the secondary lyrical theme into the tonic key before an extended orchestral coda reinforces cadence.",
        "Scherzo movement alternates brisk triple-meter string articulation with a cantabile woodwind trio in the subdominant register.",
    ],
    2: [
        "Thylakoid membrane photosystem complexes harvest incident photons to drive linear electron transport and luminal proton gradients.",
        "Chloroplast ATP synthase couples transmembrane proton motive force to phosphorylation for stromal carbon fixation reactions.",
        "Rubisco carboxylation assimilates atmospheric carbon dioxide into triose phosphates during the light-independent Calvin cycle.",
        "Stomatal guard cell turgor regulates leaf transpiration rate and intercellular carbon dioxide diffusion under varying irradiance.",
    ],
    3: [
        "Hub turnaround scheduling coordinates gate arrival buffers, baggage transfer windows, and aircraft refueling crew rotations.",
        "Airspace flow management assigns departure slot intervals to balance en-route sector capacity under convective weather rerouting.",
        "Fleet tail assignment pairs medium-haul narrowbody aircraft with sequential domestic legs while respecting maintenance check intervals.",
        "Crew pairing optimization constructs legal multi-day duty rosters aligned with rest regulations and hub connection minimums.",
    ],
}


def _contextual_text_embeddings(tokens_bytes, d_in, P_ngram, W_attn):
    T = len(tokens_bytes)
    H = np.zeros((T, d_in), dtype=float)
    for t in range(T):
        b0 = tokens_bytes[t]
        b1 = tokens_bytes[t - 1] if t > 0 else 32
        b2 = tokens_bytes[t - 2] if t > 1 else 32
        h1 = (b0 * 131 + b1 * 31 + b2 * 7) % P_ngram.shape[0]
        h2 = (b0 * 17 + b1 * 257) % P_ngram.shape[0]
        H[t] = 0.65 * P_ngram[h1] + 0.35 * P_ngram[h2]
    Q = H @ W_attn
    scores = (Q @ Q.T) / np.sqrt(float(d_in))
    mask = np.tril(np.ones((T, T), dtype=float))
    idx = np.arange(T)
    decay = np.exp(-0.18 * np.maximum(0.0, idx[:, None] - idx[None, :])) * mask
    logits = np.where(mask > 0, scores, -1e9)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits) * decay
    weights /= np.sum(weights, axis=1, keepdims=True) + 1e-12
    H_ctx = 0.55 * H + 0.45 * (weights @ H)
    H_ctx = (H_ctx - np.mean(H_ctx, axis=1, keepdims=True)) / (np.std(H_ctx, axis=1, keepdims=True) + 1e-6)
    return H_ctx


def _build_sequence(rng, T, d_in, m_dict, D_true, A_dyn, k_active, noise_std, P_ngram, W_attn, seq_idx):
    Z_true = np.zeros((T, m_dict), dtype=float)
    block_size = m_dict // 4
    dom_a = seq_idx % 4
    dom_b = (dom_a + 1 + (seq_idx // 4) % 3) % 4
    switch_t = T // 2

    text_a = _DOMAIN_CORPUS[dom_a][seq_idx % len(_DOMAIN_CORPUS[dom_a])]
    text_b = _DOMAIN_CORPUS[dom_b][(seq_idx // 2) % len(_DOMAIN_CORPUS[dom_b])]
    bytes_a = list(text_a.encode("utf-8"))[::2]
    bytes_b = list(text_b.encode("utf-8"))[::2]
    seq_bytes = (bytes_a * 3)[:switch_t] + (bytes_b * 3)[:(T - switch_t)]
    H_real = _contextual_text_embeddings(seq_bytes, d_in, P_ngram, W_attn)

    domain_labels = np.zeros(T, dtype=int)
    active_block = dom_a
    support = rng.choice(np.arange(active_block * block_size, (active_block + 1) * block_size), size=k_active, replace=False)
    z = np.zeros(m_dict, dtype=float)
    z[support] = rng.uniform(0.8, 1.6, size=k_active)
    z[support] += 0.25 * np.abs(H_real[0] @ D_true[:, support])
    Z_true[0] = z
    domain_labels[0] = dom_a

    for t in range(1, T):
        cur_dom = dom_a if t < switch_t else dom_b
        domain_labels[t] = cur_dom
        if t == switch_t:
            active_block = dom_b
            support = rng.choice(np.arange(active_block * block_size, (active_block + 1) * block_size), size=k_active, replace=False)
            z_new = np.zeros(m_dict, dtype=float)
            z_new[support] = rng.uniform(0.85, 1.65, size=k_active) + 0.25 * np.abs(H_real[t] @ D_true[:, support])
            z = 0.15 * (A_dyn @ z) + 0.85 * z_new
        else:
            text_drive = np.zeros(m_dict, dtype=float)
            blk = slice(active_block * block_size, (active_block + 1) * block_size)
            text_drive[blk] = 0.14 * np.maximum(0.0, H_real[t] @ D_true[:, blk])
            z = A_dyn @ z + text_drive + rng.normal(0.0, 0.035, size=m_dict)
        top_idx = np.argsort(np.abs(z))[-(k_active + 1):]
        z_sparse = np.zeros(m_dict, dtype=float)
        z_sparse[top_idx] = np.maximum(0.0, z[top_idx])
        Z_true[t] = z_sparse

    X_clean = Z_true @ D_true.T + 0.12 * H_real
    X_obs = X_clean + rng.normal(0.0, noise_std, size=X_clean.shape)
    return X_obs, X_clean, Z_true, domain_labels


def dataset(mode="full", split="validation", extra=False):
    seed_base = (610 if split == "validation" else 1020) + (6000 if extra else 0)
    rng = np.random.default_rng(seed_base)
    d_in = 48
    m_dict = 128 if mode == "subset" else 192
    k_active = 6
    T = 40 if mode == "subset" else 56
    n_seqs = 6 if mode == "subset" else 20

    P_ngram = rng.normal(0.0, 1.0, size=(512, d_in))
    W_attn, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_in, d_in)))

    raw_D = rng.normal(0.0, 1.0, size=(d_in, m_dict))
    D_true = raw_D / (np.linalg.norm(raw_D, axis=0, keepdims=True) + 1e-12)

    A_dyn = 0.80 * np.eye(m_dict, dtype=float)
    block_size = m_dict // 4
    for b in range(4):
        sl = slice(b * block_size, (b + 1) * block_size)
        U_b = rng.normal(0.0, 1.0, size=(block_size, 3))
        V_b = rng.normal(0.0, 1.0, size=(block_size, 3))
        skew = 0.5 * (U_b @ V_b.T - V_b @ U_b.T)
        s_norm = float(np.linalg.norm(skew, ord=2)) + 1e-12
        A_dyn[sl, sl] += 0.40 * (skew / s_norm)

    noise_std = 0.13 * (1.25 if extra else 1.0)
    train_seqs = []
    for s_i in range(n_seqs):
        Xo, _, _, _ = _build_sequence(rng, T, d_in, m_dict, D_true, A_dyn, k_active, noise_std, P_ngram, W_attn, s_i)
        train_seqs.append(Xo)

    eval_seqs = []
    eval_oracles = []
    for s_i in range(n_seqs):
        Xo, Xc, Zt, dom_y = _build_sequence(rng, T, d_in, m_dict, D_true, A_dyn, k_active, noise_std, P_ngram, W_attn, s_i + 100)
        eval_seqs.append(Xo)
        eval_oracles.append({
            "X_clean": Xc,
            "Z_true": Zt,
            "domain_labels": dom_y,
        })

    D_init = D_true + rng.normal(0.0, 0.17, size=D_true.shape)
    public_bundle = {
        "d_in": d_in,
        "m_dict": m_dict,
        "D_init": D_init,
        "train_sequences": train_seqs,
        "eval_sequences": eval_seqs,
    }
    private_oracle = {
        "D_true": D_true,
        "eval_oracles": eval_oracles,
    }
    return public_bundle, private_oracle
