# RALI: Visual-Text Representation Alignment for Zero-Shot Image Quality Assessment (Baseline Summary)

## 1. Problem Formulation and Related Literature

Zero-shot cross-domain Image Quality Assessment (IQA) predicts human Mean Opinion Scores (MOS) across unseen distortion distributions without target-domain fine-tuning. Related paradigms include vision-language prompt scoring (`CLIP-IQA`, `arXiv:2207.12396`), self-supervised and triplet contrastive quality representation learning (`arXiv:2312.06995`, `arXiv:2406.19247`, `arXiv:2411.09007`, `TRIQA` `arXiv:2507.12687`), local region-aware quality modeling (`arXiv:2606.29162`), reinforcement-learning multimodal reasoning (`VisualQuality-R1` `arXiv:2505.14460`, `arXiv:2610.33203`), and `RALI` (*Reasoning as Representation: Rethinking Visual Reinforcement Learning in Image Quality Assessment*, `Zhao et al., ICLR 2026 Oral`, `arXiv:2510.11369`).

Given a source training dataset with global `CLS` visual features $X_{\text{cls}} \in \mathbb{R}^{N \times d_v}$, spatial patch features $X_{\text{patch}} \in \mathbb{R}^{N \times P \times d_v}$ ($P = 16$), scalar MOS labels $y \in [0, 1]$, semantic scene category IDs, patch-level quality proxies, and $K$ ordered text quality anchor embeddings $T_{\text{anc}} \in \mathbb{R}^{K \times d_t}$ with anchor scores $a \in [0, 1]^K$, the model learns an LLM-free visual-to-quality representation mapping evaluated zero-shot across unseen distortion suites.

## 2. Baseline Vanilla RALI Model (`model.py`)

The baseline forms a global visual representation $x_g = \alpha_{\text{cls}} x_{\text{cls}} + (1 - \alpha_{\text{cls}}) \frac{1}{P}\sum_{p=1}^P x_{\text{patch}, p}$, maps each training MOS $y_i$ to soft Gaussian weights over the $K$ text anchors $T_{\text{anc}}$, fits a ridge-regularized linear projector $W \in \mathbb{R}^{d_v \times d_t}$, and predicts test image and patch quality scores via temperature-scaled cosine softmax similarity between projected visual embeddings and normalized text anchors.

## 3. Benchmark Suites and Evaluation Metrics

Models are trained exclusively on `koniq_source_mix` and evaluated across 7 datasets (`koniq_source_mix` plus 6 unseen zero-shot distortion domains: `spaq_motion_blur`, `jpeg_block_artifact`, `night_shot_noise`, `hdr_overexposure_clip`, `color_haze_shift`, and `local_patch_degradation`). Evaluation reports `mse = 1 - 0.45*mean_zero_shot_srcc - 0.35*mean_zero_shot_plcc + 0.12*excess_content_leakage - 0.08*worst_region_hit_rate`, per-dataset `SRCC`, `PLCC`, `RMSE`, 5-way semantic scene linear probe accuracy on `quality_embeddings`, top-3 worst-region localization hit rate on `patch_quality_scores`, and paired comparisons against `CLIP-IQA`, `TRIQA`, and `Vanilla RALI`.
