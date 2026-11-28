"""Temporal Sparse Autoencoder (T-SAE) benchmark over multi-domain text/code contextual activations & controlled Koopman dynamics."""
import numpy as np

_DOMAIN_CORPUS = {
    0: [  # Scientific ML & Mathematical Optimization prose
        "Orthogonal nullspace projection eliminates linear equality constraints while preserving quadratic curvature on active polytope faces.",
        "Sparse autoencoders decompose residual stream activations into monosemantic dictionary features across sequential transformer tokens.",
        "Regularized Koopman operators approximate nonlinear latent state transitions via low-rank spectral modes and innovation gating.",
        "Riemannian natural gradient updates adapt search covariance matrices invariant to orthogonal coordinate rotations in high dimensions.",
    ],
    1: [  # Python Systems & Algorithmic Source Code
        "def solve_adjoint(v_cotangent, Z_basis, L_chol): return -(Z_basis @ np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, Z_basis.T @ v_cotangent)))",
        "for step_idx in range(max_iters): residual = X_obs - Z_code @ D_atoms.T; Z_code = np.maximum(0.0, Z_code + lr * (residual @ D_atoms))",
        "class StreamingTokenizer: def append(self, byte_val): state = self.goto[self.state, byte_val]; return self.emit_interval(state)",
        "if delta_norm > gate_threshold: alpha_persist = np.exp(-0.5 * (delta_norm / scale_med) ** 2) else: alpha_persist = 1.0",
    ],
    2: [  # Clinical ICU & Electrophysiology Narrative Notes
        "Twelve lead electrocardiogram demonstrates sinus rhythm with intermittent premature ventricular complexes and ST segment depression.",
        "Bilateral frontoparietal electroencephalogram reveals generalized theta slowing and paroxysmal spike wave discharges during sleep.",
        "Arterial blood gas and hemodynamic monitoring indicate stabilized mean arterial pressure following titrated vasopressor infusion.",
        "Continuous telemetry confirms resolution of atrioventricular conduction delay with normalized PR interval across precordial leads.",
    ],
    3: [  # Distributed Systems & Kernel Telemetry Logs
        "WARN kernel nvme0n1 queue depth saturation detected latency p99 spiked to 18.4ms during background compaction flush.",
        "INFO raft_consensus term=42 leader_lease renewed quorum_ack=5/5 replication_lag_bytes=0 commit_index=984120.",
        "ERROR tcp_retransmit socket_timeout peer=10.24.8.19:8443 congestion_window halved fast_recovery triggered.",
        "INFO allocator_arena slab_reclaim freed=256MB fragmentation_ratio=0.07 active_worker_threads=16 pinned_cpu=0.",
    ],
}


def _contextual_text_embeddings(tokens_bytes, d_in, P_ngram, W_attn):
    """Deterministic contextual residual-stream activation extractor over real byte/character n-grams + causal self-attention."""
    T = len(tokens_bytes)
    H = np.zeros((T, d_in), dtype=float)
    for t in range(T):
        b0 = tokens_bytes[t]
        b1 = tokens_bytes[t - 1] if t > 0 else 32
        b2 = tokens_bytes[t - 2] if t > 1 else 32
        h1 = (b0 * 131 + b1 * 31 + b2 * 7) % P_ngram.shape[0]
        h2 = (b0 * 17 + b1 * 257) % P_ngram.shape[0]
        H[t] = 0.65 * P_ngram[h1] + 0.35 * P_ngram[h2]
    # Causal contextual mixing (simulating middle-layer transformer residual stream)
    Q = H @ W_attn
    scores = (Q @ Q.T) / np.sqrt(float(d_in))
    mask = np.tril(np.ones((T, T), dtype=float))
    # Exponential recency decay + causal mask
    idx = np.arange(T)
    decay = np.exp(-0.18 * np.maximum(0.0, idx[:, None] - idx[None, :])) * mask
    logits = np.where(mask > 0, scores, -1e9)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits) * decay
    weights /= np.sum(weights, axis=1, keepdims=True) + 1e-12
    H_ctx = 0.55 * H + 0.45 * (weights @ H)
    # LayerNorm per token
    H_ctx = (H_ctx - np.mean(H_ctx, axis=1, keepdims=True)) / (np.std(H_ctx, axis=1, keepdims=True) + 1e-6)
    return H_ctx


def _build_sequence(rng, T, d_in, m_dict, D_true, K_true, k_active, noise_std, P_ngram, W_attn, seq_idx):
    Z_true = np.zeros((T, m_dict), dtype=float)
    block_size = m_dict // 4
    dom_a = seq_idx % 4
    dom_b = (dom_a + 1 + (seq_idx // 4) % 3) % 4
    switch_t = T // 2

    text_a = _DOMAIN_CORPUS[dom_a][seq_idx % len(_DOMAIN_CORPUS[dom_a])]
    text_b = _DOMAIN_CORPUS[dom_b][(seq_idx // 2) % len(_DOMAIN_CORPUS[dom_b])]
    # Subsample word-level stride tokens (every 2 bytes) to produce realistic token-level transitions
    bytes_a = list(text_a.encode("utf-8"))[::2]
    bytes_b = list(text_b.encode("utf-8"))[::2]
    seq_bytes = (bytes_a * 3)[:switch_t] + (bytes_b * 3)[:(T - switch_t)]
    H_real = _contextual_text_embeddings(seq_bytes, d_in, P_ngram, W_attn)

    # Couple real contextual text stream with structured sparse semantic factors & regime boundary at t = switch_t
    domain_labels = np.zeros(T, dtype=int)
    active_block = dom_a
    support = rng.choice(np.arange(active_block * block_size, (active_block + 1) * block_size), size=k_active, replace=False)
    z = np.zeros(m_dict, dtype=float)
    z[support] = rng.uniform(0.8, 1.6, size=k_active)
    # Modulate initial amplitudes by real text projection onto dictionary block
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
            z = 0.15 * (K_true @ z) + 0.85 * z_new
        else:
            text_drive = np.zeros(m_dict, dtype=float)
            blk = slice(active_block * block_size, (active_block + 1) * block_size)
            text_drive[blk] = 0.14 * np.maximum(0.0, H_real[t] @ D_true[:, blk])
            z = K_true @ z + text_drive + rng.normal(0.0, 0.035, size=m_dict)
        top_idx = np.argsort(np.abs(z))[-(k_active + 1):]
        z_sparse = np.zeros(m_dict, dtype=float)
        z_sparse[top_idx] = np.maximum(0.0, z[top_idx])
        Z_true[t] = z_sparse

    # Blend sparse generative signal with real contextual token stream residual (12% real contextual nuance) + syntactic noise
    X_clean = Z_true @ D_true.T + 0.12 * H_real
    X_obs = X_clean + rng.normal(0.0, noise_std, size=X_clean.shape)
    return X_obs, X_clean, Z_true, domain_labels, switch_t


def dataset(mode="full", split="validation", extra=False, m_override=None):
    seed_base = (610 if split == "validation" else 1020) + (6000 if extra else 0) + (m_override or 0)
    rng = np.random.default_rng(seed_base)
    d_in = 48
    m_dict = m_override if m_override is not None else (128 if mode == "subset" else 192)
    k_active = 6
    T = 40 if mode == "subset" else 56
    n_seqs = 6 if mode == "subset" else 20

    P_ngram = rng.normal(0.0, 1.0, size=(512, d_in))
    W_attn, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_in, d_in)))

    raw_D = rng.normal(0.0, 1.0, size=(d_in, m_dict))
    D_true = raw_D / (np.linalg.norm(raw_D, axis=0, keepdims=True) + 1e-12)

    # Low-rank + damped persistence Koopman operator K_true (4 semantic topic blocks)
    K_true = 0.80 * np.eye(m_dict, dtype=float)
    block_size = m_dict // 4
    for b in range(4):
        sl = slice(b * block_size, (b + 1) * block_size)
        U_b = rng.normal(0.0, 1.0, size=(block_size, 3))
        V_b = rng.normal(0.0, 1.0, size=(block_size, 3))
        Skew = 0.5 * (U_b @ V_b.T - V_b @ U_b.T)
        s_norm = float(np.linalg.norm(Skew, ord=2)) + 1e-12
        K_true[sl, sl] += 0.40 * (Skew / s_norm)

    noise_std = 0.13 * (1.25 if extra else 1.0)
    train_seqs = []
    for s_i in range(n_seqs):
        Xo, _, _, _, _ = _build_sequence(rng, T, d_in, m_dict, D_true, K_true, k_active, noise_std, P_ngram, W_attn, s_i)
        train_seqs.append(Xo)

    eval_cases = []
    for s_i in range(n_seqs):
        Xo, Xc, Zt, dom_y, sw_t = _build_sequence(rng, T, d_in, m_dict, D_true, K_true, k_active, noise_std, P_ngram, W_attn, s_i + 100)
        eval_cases.append({
            "seq_id": s_i,
            "X_obs": Xo,
            "X_clean": Xc,
            "Z_true": Zt,
            "domain_labels": dom_y,
            "switch_step": sw_t,
        })

    return {
        "d_in": d_in,
        "m_dict": m_dict,
        "k_active": k_active,
        "D_init": (D_true + rng.normal(0.0, 0.17, size=D_true.shape)),
        "D_true": D_true,
        "K_true": K_true,
        "train_sequences": train_seqs,
        "eval_cases": eval_cases,
    }
