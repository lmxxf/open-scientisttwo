# Temporal Sparse Autoencoders for Sequential Representations

## 1. Problem Formulation

Sparse Autoencoders (SAEs) decompose sequential neural activations $X_t \in \mathbb{R}^{d_{\text{in}}}$ ($t = 1, \dots, T$) into sparse nonnegative latent codes $Z_t \in \mathbb{R}_+^{m_{\text{dict}}}$ ($m_{\text{dict}} > d_{\text{in}}$) over unit-norm dictionary columns $D \in \mathbb{R}^{d_{\text{in}} \times m_{\text{dict}}}$ (`ReLU-SAE`, `arXiv:2309.08600`; `Gated SAE`, `arXiv:2404.16014`; `TopK SAE`, `arXiv:2406.04093`; `JumpReLU SAE`, `arXiv:2407.14435`; `Gemma Scope`, `arXiv:2408.05147`; `T-SAE`, `Bhalla et al., ICLR 2026`, `arXiv:2511.05541`).

Given unlabeled training sequences $\{X^{(s)}\}_{s=1}^N$ with $X^{(s)} \in \mathbb{R}^{T \times d_{\text{in}}}$ and an initial dictionary $D_{\text{init}}$, a temporal sparse autoencoder estimates a refined unit-column dictionary $\hat{D} \in \mathbb{R}^{d_{\text{in}} \times m_{\text{dict}}}$, nonnegative sparse trajectories $\hat{Z} \in \mathbb{R}_+^{T \times m_{\text{dict}}}$, and reconstructions $\hat{X} = \hat{Z} \hat{D}^\top$ on evaluation sequences.

## 2. Baseline Method (`model.py`)

Following temporal smoothness formulations (`arXiv:2511.05541`), `model.py` implements a Laplacian Temporal Sparse Autoencoder (`Laplacian T-SAE`). Each sequence $X \in \mathbb{R}^{T \times d_{\text{in}}}$ is encoded by minimizing the temporally regularized sparse coding objective:
$$\min_{Z \ge 0} \frac{1}{2} \|X - Z D^\top\|_F^2 + \lambda \|Z\|_1 + \frac{\gamma}{2} \sum_{t=1}^{T-1} \|Z_{t+1} - Z_t\|_2^2,$$
via nonnegative proximal gradient updates with Lipschitz step size $\eta = 0.92 / (\|D\|_2^2 + 4\gamma)$:
$$Z^{(k+1)} = \max\bigl(0,\; Z^{(k)} - \eta \bigl((Z^{(k)} D^\top - X) D + \gamma L_{\text{temp}} Z^{(k)}\bigr) - \eta \lambda \mathbf{1}\bigr),$$
where $(L_{\text{temp}} Z)_t = 2 Z_t - Z_{t-1} - Z_{t+1}$ for interior steps and one-sided differences at boundaries. On `train_sequences`, `model.py` alternates sparse encoding with diagonal-preconditioned dictionary column updates followed by unit $\ell_2$ column normalization.

## 3. Evaluation Metrics

Evaluation measures normalized clean signal reconstruction error `normalized_clean_mse` and Fraction of Variance Explained `fve`, latent feature support recovery `precision`, `recall`, and `f1`, and downstream linear classification `probe_accuracy`, combined into the primary loss `mse = 0.45 * normalized_clean_mse + 0.35 * (1.0 - f1) + 0.20 * (1.0 - probe_accuracy)`.
