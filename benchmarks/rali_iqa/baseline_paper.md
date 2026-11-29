# RALI: Visual-Text Representation Alignment for Zero-Shot Image Quality Assessment

## 1. Problem Formulation

Zero-shot cross-domain Image Quality Assessment (IQA) predicts perceptual Mean Opinion Scores (MOS) across unseen distortion distributions without target-domain fine-tuning (`CLIP-IQA`, `arXiv:2207.12396`; `arXiv:2312.06995`; `arXiv:2406.19247`; `arXiv:2411.09007`; `VisualQuality-R1`, `arXiv:2505.14460`; `TRIQA`, `arXiv:2507.12687`; `RALI`, `Zhao et al., ICLR 2026 Oral`, `arXiv:2510.11369`).

Given a source training split containing global `CLS` tokens $X_{\text{cls}} \in \mathbb{R}^{N_{\text{tr}} \times d_v}$, spatial patch tokens $X_{\text{patch}} \in \mathbb{R}^{N_{\text{tr}} \times P \times d_v}$ ($P = 16$), scalar MOS labels $y \in [0, 1]^{N_{\text{tr}}}$, and $K$ ordered text quality anchor embeddings $T_{\text{anc}} \in \mathbb{R}^{K \times d_t}$ with anchor scores $a \in [0, 1]^K$, the model predicts scalar quality scores $\hat{y} \in \mathbb{R}^N$ on held-out evaluation datasets.

## 2. Baseline Method (`model.py`)

`model.py` implements Vanilla RALI (`arXiv:2510.11369`). Each image is represented by a convex combination of its global token and mean-pooled patch tokens:
$$x_g = \alpha_{\text{cls}} x_{\text{cls}} + (1 - \alpha_{\text{cls}}) \frac{1}{P} \sum_{p=1}^P x_{\text{patch}, p}.$$
Each training MOS $y_i$ is mapped to Gaussian soft weights $w_{i,k} \propto \exp(-(y_i - a_k)^2 / (2 \sigma^2))$ ($\sigma = 0.15$) over the $K$ text anchors to form target embeddings $Y_i = \sum_{k=1}^K w_{i,k} T_{\text{anc}, k}$. A ridge-regularized linear projector $W = (X_g^\top X_g + \lambda I_{d_v})^{-1} X_g^\top Y$ maps visual features into the text anchor space. At test time, projected embeddings $z = x_g W$ are $\ell_2$-normalized and scored via temperature-scaled cosine softmax similarity against $\ell_2$-normalized text anchors:
$$\hat{y} = \sum_{k=1}^K p_k a_k, \qquad p_k = \frac{\exp(\langle \hat{z}, \hat{T}_{\text{anc}, k} \rangle / \tau)}{\sum_{j=1}^K \exp(\langle \hat{z}, \hat{T}_{\text{anc}, j} \rangle / \tau)}.$$

## 3. Evaluation Metrics

Models are trained on `koniq_source_mix` and evaluated across `koniq_source_mix` plus six unseen zero-shot distortion datasets (`spaq_motion_blur`, `jpeg_block_artifact`, `night_shot_noise`, `hdr_overexposure_clip`, `color_haze_shift`, and `local_patch_degradation`). Each dataset is scored by Spearman rank-order correlation (`SRCC`), Pearson linear correlation (`PLCC`), and `RMSE`, with primary loss `mse = 1.0 - 0.5 * (mean_zero_shot_srcc + mean_zero_shot_plcc)` over the six zero-shot datasets.
