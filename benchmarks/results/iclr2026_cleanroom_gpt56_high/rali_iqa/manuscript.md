# Standardized Nyström Anchor Alignment for Source-Only Cross-Domain Image Quality Assessment

## Abstract
Cross-domain no-reference image quality assessment must preserve agreement with human judgments under distortion distributions absent from training. We present Standardized Nyström Anchor Alignment (SNAA), a deterministic source-only estimator that maps a standardized mixture of global and mean-pooled patch tokens into a language-defined quality space. Gaussian interpolation of ordered quality anchors supplies continuous embedding targets, while a radial-basis-function (RBF) kernel and a rank-capped Nyström map provide nonlinear visual-to-text alignment. Kernel bandwidth and ridge regularization are selected using a source-only spectral criterion. The final predictor contains one RBF member and one clean inference view; the linear branch, episodic member, pseudo-domain objective, multi-view consensus, and uncertainty weighting are disabled. Across six unseen validation distortion datasets, SNAA obtains mean SRCC 0.6796 and mean PLCC 0.6843, giving the prescribed primary loss $1-0.5(\overline{\mathrm{SRCC}}+\overline{\mathrm{PLCC}})=0.318049$, compared with 0.573743 for TRIQA and 0.748304 for vanilla RALI. On a held-out test split, it obtains mean SRCC 0.6613, mean PLCC 0.6349, and primary loss 0.351927. The estimator has a unique ridge solution, induces a positive-semidefinite approximate kernel, returns scores within the convex hull of the anchor scores, and is invariant to patch-token permutations. Its main computational costs are an explicit quadratic source distance matrix and repeated Nyström eigendecompositions.

## Introduction
## Introduction

No-reference image quality assessment (NR-IQA) predicts perceptual quality without a pristine reference. The difficult regime is transfer rather than source-domain interpolation: a predictor can accurately fit source mean-opinion scores (MOS) while relying on content or acquisition cues that fail under unseen blur, compression, noise, clipping, color shift, or spatially localized corruption.

Vision-language representations provide a useful inductive bias because perceptual quality can be expressed through ordered textual descriptions. CLIP-IQA demonstrated that paired language prompts expose transferable priors for image appearance and quality [7]. RALI subsequently argued that reasoning-trained models generalize by converting redundant visual representations into compact text-aligned representations, and proposed direct alignment to avoid expensive language-model reasoning at inference [1]. We retain this representation-alignment principle but address a narrower computational question: how can a fixed visual representation be mapped nonlinearly into the anchor space using only one labeled source distribution?

Let each source image provide a global token, a collection of patch tokens, and a scalar MOS, while fixed text embeddings represent ordered quality anchors. Target datasets provide image tokens only. SNAA first combines global and average local evidence and standardizes every coordinate using source statistics. It then converts each MOS into a Gaussian-weighted text embedding, approximates an RBF kernel through deterministic Nyström features, fits a centered ridge map, and decodes the predicted embedding by temperature-scaled cosine similarity to the anchors. No target tokens or labels enter fitting, bandwidth selection, regularization selection, or calibration.

The final estimator is deliberately compact. Its active computation contains no parallel linear map, episodic token-statistics model, cross-fitted ensemble, pseudo-domain optimization, test-time perturbation average, or uncertainty reweighting. This separation makes the empirical attribution precise: the reported prediction is produced by source-standardized nonlinear anchor alignment alone.

The contributions are fourfold. First, we formulate a deterministic source-only RBF alignment model with continuous language-anchor supervision. Second, we specify the implemented Nyström truncation, source spectral selection rule, ridge normalization, numerical failure conditions, and inference decoder exactly. Third, we establish uniqueness, positive semidefiniteness, bounded output, patch-permutation invariance, and explicit time and space complexity. Fourth, we evaluate the method on six unseen distortion families and provide component ablations that isolate nonlinear rank, global-local fusion, the linear branch, source spectral selection, and multi-view inference.

## Related Work
## Related Work

### Vision-language and contrastive IQA

RALI maps visual features into compact quality-related text representations and is the closest conceptual predecessor to SNAA [1]. TRIQA instead learns quality-aware features from ordered distortion triplets, combining content and quality information under limited subjective supervision [2]. VisualQuality-R1 uses reinforcement learning to rank and a Thurstone comparison model, producing both numerical judgments and quality descriptions [3]. CLIP-IQA established the earlier prompt-pairing paradigm for zero-shot assessment of image look and feel [7]. SNAA differs from these systems by assuming fixed visual and textual tokens and learning only a closed-form, source-fitted nonlinear alignment layer.

Contrastive NR-IQA methods learn distortion-sensitive representations directly. CSFIQA combines scale contrast with selective attention to distinguish quality information across viewing scales [4]. LML-IQA models local patch manifolds and uses salient patches in intra- and inter-image contrastive objectives [5]. SaTQA combines supervised contrastive degradation pretraining, convolution-transformer streams, and patch attention for transfer to unknown authentic distortions [6]. These methods motivate transferable quality representations, whereas SNAA studies the regression geometry after token extraction and consequently has substantially less representational capacity.

### Conditioning, prompting, ranking, and specialized quality models

Top-k CLIP-neighbor retrieval has been used to generate textual prompts for images [8]. That work illustrates neighborhood-mediated transfer between image and text spaces, but SNAA uses fixed ordered quality anchors and performs neither prompt retrieval nor generation. Scale-guided hypernetworks condition super-resolution quality rules on a known scale factor [9]; SNAA has no target metadata or dynamically generated predictor. Vita-CLIP uses visual and textual prompting with a frozen backbone to balance supervised and zero-shot video recognition [10]. Its task is not IQA, but its frozen-representation setting highlights the broader supervised-versus-transfer trade-off that motivates lightweight adaptation layers.

DetectLLM studies zero-shot machine-generated-text detection through log-rank statistics and perturbations [11]. It does not provide evidence about visual quality, but it demonstrates that zero-shot accuracy, perturbation cost, and inference efficiency must be reported separately. Multi-method boosting has improved IQA by fusing complementary estimators [12]. In contrast, the selected SNAA model removes rather than combines a redundant linear branch. LEIQ-Assessor predicts overall MOS together with six low-light enhancement attributes through multi-task learning [13], exposing quality dimensions such as noise, exposure, color fidelity, and naturalness that a single scalar anchor decoder cannot disentangle. Distortion-ranking methods learn relative order when absolute scores are difficult to model [14]; SNAA uses ordered scalar anchor coordinates but does not impose a pairwise ranking loss or guarantee monotonicity in the text-embedding geometry. Quality assessment for text simplification likewise separates grammaticality, meaning preservation, and simplicity [15]. Although outside vision, it reinforces the distinction between multidimensional quality and the single scalar target considered here.

## Methodology
## Methodology

### Problem formulation

Let the labeled source set be $\mathcal{S}=\{(c_i,P_i,y_i)\}_{i=1}^{N}$, where $c_i\in\mathbb{R}^{d_v}$ is a global token, $P_i=(p_{i1},\ldots,p_{iP})$ contains $P$ patch tokens in $\mathbb{R}^{d_v}$, and $y_i\in[0,1]$ is MOS. The evaluated representation has $P=16$. Let $A=(A_1,\ldots,A_K)^\top\in\mathbb{R}^{K\times d_t}$ contain at least two fixed text anchors, with scores $a_k\in[0,1]$. Every anchor must have finite norm strictly greater than $\epsilon=10^{-12}$. All arithmetic uses float64 arrays, and configured finite-value checks reject non-finite inputs or outputs.

The selected computation is a single RBF member. The episodic member, linear feature branch, cross-fitted stacker, pseudo-domain objective, multi-view consensus, and uncertainty weighting are inactive.

### Source-standardized visual representation

Global and local tokens are combined as

$$
g_i=\alpha c_i+(1-\alpha)\frac{1}{P}\sum_{p=1}^{P}p_{ip},\qquad \alpha=0.6.
$$

For coordinate $j$, the source population mean and standard deviation are

$$
\mu_j=\frac{1}{N}\sum_{i=1}^{N}g_{ij},\qquad
v_j=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(g_{ij}-\mu_j)^2}.
$$

The implemented scale is

$$
s_j=\begin{cases}v_j,&v_j>10^{-8},\\1,&v_j\leq10^{-8},\end{cases}
\qquad x_i=(g_i-\mu)\oslash s.
$$

Target examples reuse the source-derived $\mu$ and $s$.

### Gaussian anchor targets

With anchor bandwidth $\sigma=0.15$, each source score is converted into

$$
q_{ik}=\frac{\exp(-(y_i-a_k)^2/(2\sigma^2))}{\sum_{\ell=1}^{K}\exp(-(y_i-a_\ell)^2/(2\sigma^2))},
\qquad T_i=\sum_{k=1}^{K}q_{ik}A_k.
$$

The original, unnormalized anchors are used in $T_i$. Numerically, each softmax subtracts its row maximum and clips the shifted exponent arguments to $[-700,0]$.

### Deterministic Nyström RBF representation

Compute all source pairwise squared distances and define

$$
m=\sqrt{\operatorname{median}\{\lVert x_i-x_j\rVert_2^2:i<j,\ \lVert x_i-x_j\rVert_2^2>0\}}.
$$

Coincident pairs are excluded, and fitting fails explicitly if no positive pairwise distance exists. Candidate bandwidths are $h\in\{0.5m,m,2m\}$, with

$$
k_h(x,x')=\exp\left(-\frac{\lVert x-x'\rVert_2^2}{2h^2}\right).
$$

Let $r=\min(N,512)$. If $r=N$, all source examples are landmarks. Otherwise, $r$ integer-valued indices are selected by evenly spaced positions from the first through the last source row. For landmark matrix $L$ and Gram matrix $K_{LL}$, compute

$$
K_{LL}=V\operatorname{diag}(\gamma_1,\ldots,\gamma_r)V^\top.
$$

An eigenvalue is retained exactly when

$$
\gamma_j>\epsilon_{\mathrm{mach}}\max(1,r)\max\left(1,\max_{\ell}|\gamma_\ell|\right).
$$

Numerical null directions are truncated, and fitting fails if no positive eigendirection remains. With retained matrices $V_+$ and $\Gamma_+$,

$$
\phi_h(x)=k_h(x,L)V_+\Gamma_+^{-1/2}.
$$

This induces $\widetilde{k}_h(x,x')=\phi_h(x)\phi_h(x')^\top$. No linear features are concatenated.

### Source spectral selection and centered ridge fitting

For each bandwidth, collect source features in $\Phi$ and targets in $T$, then center them:

$$
\Phi_c=\Phi-\mathbf{1}\bar\phi^\top,\qquad T_c=T-\mathbf{1}\bar T^\top.
$$

For the unscaled singular value decomposition $\Phi_c=U\operatorname{diag}(\delta_j)V^\top$, the selector evaluates ridge candidates $\lambda\in\{0.01,0.1,1,10\}$ using

$$
h_j^{\mathrm{sel}}(\lambda)=\frac{\delta_j^2}{\delta_j^2+\lambda},
$$

$$
G(h,\lambda)=
\frac{\lVert U\operatorname{diag}(h_j^{\mathrm{sel}})U^\top T_c-T_c\rVert_F^2/(Nd_t)}{\left(1-\frac{1}{N}\sum_j h_j^{\mathrm{sel}}\right)^2}.
$$

The candidate with minimum $G$ is selected, with smaller $h$ and then smaller $\lambda$ resolving exact ties. The denominator must be finite and strictly greater than $10^{-12}$.

The final coefficient matrix is fitted by the implementation's mean-normalized ridge objective

$$
B=\arg\min_B\frac{1}{N}\lVert\Phi_cB-T_c\rVert_F^2+\lambda\lVert B\rVert_F^2,
$$

and therefore

$$
B=\left(\frac{1}{N}\Phi_c^\top\Phi_c+\lambda I\right)^{-1}\frac{1}{N}\Phi_c^\top T_c.
$$

The fitted spectral gains are $\delta_j^2/(\delta_j^2+N\lambda)$, whereas the selection score uses $\delta_j^2/(\delta_j^2+\lambda)$. Thus $G$ is a generalized-cross-validation-inspired source criterion, not exact GCV for the final mean-normalized ridge objective. This normalization difference is part of the implemented procedure.

### Anchor decoding

For target standardized feature $x_*$,

$$
z_*=(\phi_h(x_*)-\bar\phi)B+\bar T.
$$

The implementation raises an explicit error whenever $\lVert z_*\rVert_2\leq10^{-12}$. Otherwise, with $\widehat z_*=z_*/\lVert z_*\rVert_2$, $\widehat A_k=A_k/\lVert A_k\rVert_2$, and temperature $\tau=0.25$,

$$
p_k(x_*)=\frac{\exp(\widehat z_*^\top\widehat A_k/\tau)}{\sum_{\ell=1}^{K}\exp(\widehat z_*^\top\widehat A_\ell/\tau)},
\qquad \widehat y_* = \sum_{k=1}^{K}p_k(x_*)a_k.
$$

Prediction uses one clean deterministic view.

### Algorithm

```text
Algorithm 1: Standardized Nyström Anchor Alignment
Input: source global tokens C, patch tokens P, MOS y,
       text anchors A and anchor scores a; target token batches
Output: one quality score per target image

1. Validate ranks, dimensions, finite values, and anchor norms > 1e-12.
2. Form each source vector g_i = 0.6 c_i + 0.4 mean_p(p_ip).
3. Compute source coordinate means and population standard deviations.
   Replace every scale at or below 1e-8 by 1, then standardize the source.
4. Convert each MOS to an unnormalized-anchor embedding target using
   Gaussian score weights with bandwidth 0.15.
5. Materialize all source pairwise squared distances. Exclude zero distances,
   compute their median distance scale m, and form {0.5m, m, 2m}.
6. Select at most 512 evenly spaced source-row landmarks.
7. For each candidate RBF bandwidth:
   a. Build and eigendecompose the landmark Gram matrix.
   b. Truncate eigenvalues at the stated machine-precision threshold;
      fail if no positive eigendirection remains.
   c. Construct and center source Nyström features.
   d. Evaluate the source spectral score for {0.01, 0.1, 1, 10}.
8. Select the minimum-score bandwidth/ridge pair, breaking exact ties by
   smaller bandwidth and then smaller ridge.
9. Fit mean-normalized centered ridge regression to the anchor targets.
10. For each target image:
    a. Form its 0.6/0.4 global-local summary and apply source standardization.
    b. Reconstruct the selected Nyström map and predict its text embedding.
    c. Raise an error if the embedding norm is at or below 1e-12.
    d. Apply cosine softmax against normalized anchors at temperature 0.25.
    e. Return the probability-weighted anchor score.
```

### Theoretical properties

**Theorem 1 (unique ridge solution).** For every candidate $\lambda>0$, $N^{-1}\Phi_c^\top\Phi_c+\lambda I$ is positive definite because, for nonzero $b$,

$$
b^\top\left(\frac{1}{N}\Phi_c^\top\Phi_c+\lambda I\right)b
=\frac{1}{N}\lVert\Phi_cb\rVert_2^2+\lambda\lVert b\rVert_2^2>0.
$$

Hence the fitted coefficient matrix is unique.

**Proposition 1 (positive-semidefinite approximate kernel).** For arbitrary finite coefficients $\beta_i$,

$$
\sum_{i,j}\beta_i\beta_j\widetilde{k}_h(x_i,x_j)
=\left\lVert\sum_i\beta_i\phi_h(x_i)\right\rVert_2^2\geq0.
$$

Truncating the numerical null eigenspace therefore preserves positive semidefiniteness.

**Proposition 2 (bounded prediction).** Since $p_k>0$ and $\sum_kp_k=1$,

$$
\min_k a_k\leq\widehat y_*\leq\max_k a_k.
$$

Anchors in $[0,1]$ consequently imply predictions in $[0,1]$ without clipping.

**Proposition 3 (patch-permutation invariance).** Patch tokens enter the active computation only through their arithmetic mean. Any permutation of the $P$ patch indices leaves the prediction unchanged.

**Proposition 4 (continuity on the accepted domain).** With fitted parameters fixed, the prediction is continuous wherever $\lVert z_*\rVert_2>10^{-12}$. The implementation is intentionally undefined at and below this threshold rather than applying a silent fallback.

These properties do not establish monotonicity in MOS, an ordinal geometry for the text embeddings, or robustness to arbitrary domain shift.

### Complexity

Let $s\leq r\leq\min(N,512)$ be the retained Nyström dimension and let $M$ be the number of images in one target dataset. Source pooling costs $O(NPd_v)$. Constructing the explicit source distance matrix costs $O(N^2d_v)$ time and $O(N^2)$ memory. For each of three bandwidths, landmark distances, eigendecomposition, kernel evaluation, feature multiplication, and feature SVD cost

$$
O(r^2d_v+r^3+Nrd_v+Nrs+Ns\min(N,s)).
$$

Target construction adds $O(NKd_t)$, and the final ridge fit costs $O(Ns^2+s^3+Nsd_t)$ because $s\leq N$. Peak working storage, excluding supplied token tensors, is $O(N^2+Nd_v+Ns+r^2+sd_t+Kd_t)$.

For a target dataset, pooling and scoring cost

$$
O(MPd_v+r^2d_v+r^3+Mrd_v+Mrs+Msd_t+MKd_t).
$$

The $r^2d_v+r^3$ term appears for each dataset because the implementation reconstructs and eigendecomposes the landmark Gram matrix during prediction instead of caching its eigensystem.

## Experiments
## Experiments

### Protocol and metric

The labeled source is a KonIQ-derived mixture. Evaluation covers six unseen distortion datasets: SPAQ motion blur, JPEG blocking, night-shot noise, HDR overexposure/clipping, color/haze shift, and localized patch degradation. Model fitting uses only source labels and tokens; target-specific fitting and calibration are absent from the estimator.

For target dataset $d$, SRCC measures rank agreement, PLCC measures linear agreement, and RMSE measures score error. The evaluator's primary field is named `mse`, but it is the following equal-dataset correlation loss rather than samplewise mean-squared error:

$$
\mathcal{L}_{\mathrm{primary}}=1-\frac{1}{2}\left(\frac{1}{6}\sum_{d=1}^{6}\mathrm{SRCC}_d+\frac{1}{6}\sum_{d=1}^{6}\mathrm{PLCC}_d\right).
$$

Lower is better.

### Validation results

| Method | Mean SRCC | Mean PLCC | Primary loss |
|---|---:|---:|---:|
| CLIP-IQA | 0.2808 | 0.2161 | 0.751546 |
| TRIQA | 0.4496 | 0.4029 | 0.573743 |
| Vanilla RALI | 0.2638 | 0.2396 | 0.748304 |
| SNAA | **0.6796** | **0.6843** | **0.318049** |

SNAA improves the primary loss by 0.255694 relative to TRIQA and by 0.430255 relative to vanilla RALI. Its source SRCC and PLCC are 0.8837 and 0.8918, whereas vanilla RALI reaches higher source correlations of 0.9283 and 0.9210 but transfers substantially worse. The measured end-to-end runtime is 55.8131 ms, although hardware and batch-size metadata are unavailable.

| Validation dataset | SRCC | PLCC | RMSE |
|---|---:|---:|---:|
| Source mixture | 0.8837 | 0.8918 | 0.1111 |
| Motion blur | 0.7990 | 0.8662 | 0.1696 |
| JPEG blocking | 0.6643 | 0.6363 | 0.1630 |
| Night-shot noise | 0.8533 | 0.8896 | 0.1908 |
| HDR overexposure/clipping | 0.4504 | 0.4291 | 0.2574 |
| Color/haze shift | 0.4769 | 0.3967 | 0.3179 |
| Localized patch degradation | 0.8338 | 0.8880 | 0.1587 |

The strongest transfer occurs for night noise, localized degradation, and motion blur. HDR clipping and color/haze shift remain substantially weaker. Across the six target families, the recorded paired primary-loss advantage over TRIQA is $0.255694\pm0.286490$ using the reported 95% t-interval radius, which is wide relative to the mean advantage.

### Held-out test results

| Method | Mean SRCC | Mean PLCC | Primary loss |
|---|---:|---:|---:|
| CLIP-IQA | 0.4718 | 0.3256 | 0.601335 |
| TRIQA | 0.5354 | 0.5016 | 0.481495 |
| Vanilla RALI | 0.4393 | 0.3339 | 0.613372 |
| SNAA | **0.6613** | **0.6349** | **0.351927** |

The test ordering agrees with validation. SNAA improves the primary loss by 0.129568 over TRIQA, 0.249408 over CLIP-IQA, and 0.261445 over vanilla RALI. The measured runtime is 54.9089 ms.

| Test dataset | SRCC | PLCC | RMSE |
|---|---:|---:|---:|
| Source mixture | 0.8570 | 0.8960 | 0.0947 |
| Motion blur | 0.8062 | 0.7594 | 0.1603 |
| JPEG blocking | 0.7288 | 0.6055 | 0.1751 |
| Night-shot noise | 0.7447 | 0.8602 | 0.2011 |
| HDR overexposure/clipping | 0.3187 | 0.2773 | 0.2421 |
| Color/haze shift | 0.4957 | 0.4137 | 0.2992 |
| Localized patch degradation | 0.8734 | 0.8932 | 0.1312 |

All six target SRCC and PLCC values are positive, but HDR overexposure remains the weakest transfer case. The paired advantage over TRIQA is $0.129568\pm0.222167$ under the reported 95% t-interval radius.

### Component ablations

All ablations below use the validation split and the same anchor decoder.

| Variant | Mean SRCC | Mean PLCC | Primary loss |
|---|---:|---:|---:|
| Selected RBF-only, single-view model | **0.6796** | **0.6843** | **0.318049** |
| Add linear feature branch | 0.6774 | 0.6634 | 0.329572 |
| Enable source pseudo-domain objective | 0.6796 | 0.6843 | 0.318049 |
| Disable source spectral selection | 0.6796 | 0.6843 | 0.318049 |
| Four-view arithmetic consensus | 0.6782 | 0.6849 | 0.318477 |
| Patch mean only, $\alpha=0$ | 0.6729 | 0.6823 | 0.322416 |
| Global token only, $\alpha=1$ | 0.6766 | 0.6797 | 0.321883 |
| Nyström rank capped at one | 0.0538 | -0.0022 | 0.974157 |

The linear branch degrades the primary loss by 0.011523, supporting its removal. The pseudo-domain objective is inert with one active member, and disabling the source spectral selector yields exactly the same reported metrics; no empirical gain is therefore attributed to either mechanism on this split. Four-view averaging is marginally worse than clean single-view inference. Both token-fusion endpoints underperform the fixed $0.6/0.4$ mixture, although the differences are small. The rank-one result shows that a single Nyström direction is insufficient; it does not establish that the rank cap of 512 is optimal.

## Limitations
## Limitations

The evidence covers one labeled source distribution and six target distortion families. This is a meaningful transfer test but cannot establish universal robustness. The family-level t-intervals are wide, and dataset sample counts are unavailable, preventing sample-weighted aggregation or image-level bootstrap intervals.

Model and component choices were made using a validation evaluation. The held-out test split reduces but does not eliminate selection risk, and broader independently locked evaluations are required. Baseline fairness is also incompletely documented because backbone, input resolution, token extraction, source supervision, tuning budget, and any evaluator-side PLCC remapping are not fully specified.

The visual representation averages patch tokens and is exactly invariant to patch order. This removes spatial layout information that may be essential for distinguishing localized artifacts with different perceptual salience. The fixed coefficient $\alpha=0.6$ is only modestly better than its two endpoints and lacks a dense independent sensitivity study.

The method relies on fixed text anchors and inherits their semantic gaps and biases. Gaussian interpolation is ordered in scalar anchor-score coordinates, but the anchor vectors need not form a monotone ordinal manifold. The softmax decoder also restricts every output to the anchor-score range, preventing extrapolation when a target domain contains qualities beyond that range.

The primary metric macro-averages correlations and therefore emphasizes ordering and linear association rather than absolute calibration. RMSE is reported, but MOS scales and calibration conventions may differ across datasets. HDR overexposure and color/haze shift remain clear failure regimes despite the favorable aggregate result.

The source spectral selector is not exact generalized cross-validation for the final mean-normalized ridge objective, and disabling it leaves the reported validation metrics unchanged. Sensitivity to anchor bandwidth 0.15, temperature 0.25, the ridge and RBF grids, the rank cap of 512, eigenvalue tolerance, and landmark ordering remains insufficiently characterized. Evenly spaced landmarks depend on source row order.

Training materializes an $N\times N$ distance matrix, giving quadratic source memory, and prediction recomputes the Nyström eigensystem for every dataset. Caching removes the latter overhead without changing results, while larger source collections would require approximate distance statistics or a different landmark procedure.

Finally, the implementation rejects text anchors and predicted embeddings with norms at or below $10^{-12}$. This explicit failure is preferable to a silent numerical fallback, but it means the estimator is not defined for every possible finite input. The theoretical properties proved here do not constitute a distribution-free generalization guarantee.

## References
- Reasoning as Representation: Rethinking Visual Reinforcement Learning in Image Quality Assessment. DOI: 10.48550/arXiv.2510.11369
- TRIQA: Image Quality Assessment by Contrastive Pretraining on Ordered Distortion Triplets. DOI: 10.48550/arXiv.2507.12687
- VisualQuality-R1: Reasoning-Induced Image Quality Assessment via Reinforcement Learning to Rank. DOI: 10.48550/arXiv.2505.14460
- Scale Contrastive Learning with Selective Attentions for Blind Image Quality Assessment. DOI: 10.48550/arXiv.2411.09007
- Contrastive Local Manifold Learning for No-Reference Image Quality Assessment. DOI: 10.48550/arXiv.2406.19247
- Transformer-based No-Reference Image Quality Assessment via Supervised Contrastive Learning. DOI: 10.48550/arXiv.2312.06995
- Exploring CLIP for Assessing the Look and Feel of Images. DOI: 10.48550/arXiv.2207.12396
- CLIP Model for Images to Textual Prompts Based on Top-k Neighbors. DOI: 10.48550/arXiv.2401.09763
- Scale Guided Hypernetwork for Blind Super-Resolution Image Quality Assessment. DOI: 10.48550/arXiv.2306.02398
- Vita-CLIP: Video and text adaptive CLIP via Multimodal Prompting. DOI: 10.48550/arXiv.2304.03307
- DetectLLM: Leveraging Log Rank Information for Zero-Shot Detection of Machine-Generated Text. DOI: 10.48550/arXiv.2306.05540
- Boosting in Image Quality Assessment. DOI: 10.48550/arXiv.1811.08429
- LEIQ-Assessor: Multi-dimensional Quality Assessment of Low-light Enhanced Images via Multi-task Learning. DOI: 10.48550/arXiv.2606.29752
- Image Quality Assessment: Learning to Rank Image Distortion Level. DOI: 10.48550/arXiv.2208.03317
- CLaC @ QATS: Quality Assessment for Text Simplification. DOI: 10.48550/arXiv.1708.05797

## Appendix A: Complete Experimental Trajectory Manifest

| Experiment | mse |
|---|---|
| baseline_source | 0.748304269 |
| baseline_subset | 0.792714873 |
| baseline_full | 0.748304269 |
| initial_subset | 0.776444860 |
| initial_full | 0.750970251 |
| seed0_subset | 0.530850266 |
| seed0_full | 0.505222518 |
| evolved0_subset | 0.844273587 |
| seed1_subset | 0.415468255 |
| seed1_eng9 | 0.493997347 |
| evolved1_eng10 | 0.504570412 |
| evolved1_eng11 | 0.484063861 |
| ablation0 | 0.519386599 |
| ablation1 | 0.331290747 |
| ablation2 | 0.485426794 |
| ablation3 | 0.483672441 |
| ablation4 | 0.478054043 |
| pruned | 0.329571787 |
| pruned_ablation0 | 0.318048993 |
| pruned_ablation1 | 0.523327794 |
| pruned_ablation2 | 0.329571787 |
| pruned_ablation3 | 0.331987884 |
| pruned_ablation4 | 0.331131623 |
| pruned_r1 | 0.318048993 |
| pruned_r1_ablation0 | 0.318048993 |
| pruned_r1_ablation1 | 0.318048993 |
| pruned_r1_ablation2 | 0.322415706 |
| pruned_r1_ablation3 | 0.321882536 |
| pruned_r1_ablation4 | 0.974157032 |
| pruned_r2 | 0.318048993 |
| rebuttal0 | 0.359255523 |
| sens_0_0 | 0.329571787 |
| sens_0_1 | 0.318048993 |
| sens_0_2 | 0.318476551 |
| final_test | 0.351927277 |
