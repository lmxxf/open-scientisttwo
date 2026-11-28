# Temporal Sparse Autoencoders for Sequential Residual-Stream Representations (Baseline Summary)

## 1. Problem Formulation and Related Literature

Sparse Autoencoders (SAEs) decompose sequential neural residual-stream activations $X_t \in \mathbb{R}^{d_{\text{in}}}$ ($t = 1, \dots, T$) into sparse nonnegative latent representations $Z_t \in \mathbb{R}_+^{m_{\text{dict}}}$ ($m_{\text{dict}} > d_{\text{in}}$) over unit-norm dictionary atoms $D \in \mathbb{R}^{d_{\text{in}} \times m_{\text{dict}}}$. Prior work includes ReLU-$\ell_1$ SAEs (`arXiv:2309.08600`), Gated SAEs (`arXiv:2404.16014`), JumpReLU SAEs (`arXiv:2407.14435`), TopK SAEs (`arXiv:2406.04093`), Gemma Scope (`arXiv:2408.05147`), temporal smoothness/contrastive `T-SAE` (`Bhalla et al., ICLR 2026`, `arXiv:2511.05541`), spatio-temporal SAEs (`arXiv:2604.03919`), temporal island SAEs (`arXiv:2611.03420`), and Koopman latent autoencoders (`arXiv:1712.09707`, `arXiv:2608.29057`).

Given unlabeled sequential training streams $\{X^{(s)}\}$ and an initial dictionary $D_{\text{init}}$, a sequential SAE estimates a dictionary $\hat{D} \in \mathbb{R}^{d_{\text{in}} \times m_{\text{dict}}}$, a latent transition operator $\hat{K} \in \mathbb{R}^{m_{\text{dict}} \times m_{\text{dict}}}$, sparse nonnegative codes $\hat{Z}_t \ge 0$, and signal reconstructions $\hat{X}_t = \hat{Z}_t \hat{D}^\top$.

## 2. Baseline Framewise ISTA Sparse Autoencoder (`model.py`)

The baseline normalizes the columns of $D_{\text{init}}$, sets $\hat{K} = I_{m_{\text{dict}}}$, and independently encodes each sequence $X \in \mathbb{R}^{T \times d_{\text{in}}}$ via $N_{\text{iter}}$ steps of nonnegative Iterative Shrinkage-Thresholding (ISTA) on $\frac{1}{2}\|X - Z D^\top\|_F^2 + \lambda \|Z\|_1$ with Lipschitz step size $\eta = 0.95 / \|D\|_2^2$:
$$Z^{(k+1)} = \max\!\bigl(0,\; Z^{(k)} - \eta (Z^{(k)} D^\top - X) D - \eta \lambda \mathbf{1}\bigr).$$

## 3. Benchmark Suites and Evaluation Metrics

The benchmark evaluates 20 contextual residual-stream sequences ($T = 56$, $d_{\text{in}} = 48$, $m_{\text{dict}} = 192$, plus dictionary width scaling $m_{\text{dict}} \in \{128, 192, 320\}$) spanning four text/code domains with mid-sequence domain transitions. Metrics include composite `mse`, Fraction of Variance Explained (`FVE`), sparse feature support `Precision`, `Recall`, and `F1`, next-step latent rollout MSE $\|Z_{t+1} - Z_t \hat{K}^\top\|_2^2$, downstream 4-way domain linear probe accuracy, transition-step selectivity, and paired comparisons against ReLU-ISTA, TopK-SAE, Gated SAE, Laplacian T-SAE, and SKAE.
