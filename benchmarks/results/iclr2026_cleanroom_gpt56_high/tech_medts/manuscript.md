# Uniform-Core Phase–Covariance Descriptors for Subject-Independent Multichannel EEG and ECG Classification

## Abstract
Subject-independent classification of multichannel physiological signals requires both channel-specific morphology and synchronous, delayed, and phase-shifted inter-channel structure. We present Uniform-Core Phase–Covariance classification, an explicit feature model followed by supervised feature selection and a deterministically seeded, class-balanced residual multilayer perceptron. Each channel is represented by temporal statistics, normalized band power, and local residual morphology. Channel pairs contribute diagonally shrunk covariance, zero-lag normalized cross-moments, seven signed lagged cross-moments, and complex unit-phasor coupling over three frequency regions. The selected configuration preserves channel identity and uses uniform channel pooling; sample-adaptive adjacency, graph message passing, and attention pooling are inactive. Training-split standardization and a Fisher-type criterion retain at most 256 coordinates before classification by a 24-unit residual MLP. Across five subject-disjoint EEG and ECG validation cohorts, the method obtains macro-F1 0.9529, balanced accuracy 0.9533, AUROC 0.9843, and the protocol-defined composite loss mse 0.042252. On the recorded test split, the corresponding values are 0.9496, 0.9500, 0.9838, and 0.045137. Component studies show sensitivity to channel identity and pairwise covariance, lag, and phase descriptors, although most removals were measured around an attention-pooled reference rather than the final uniform-core endpoint. The formulation guarantees positive-semidefinite covariance shrinkage, bounded phase coordinates, valid output probabilities, training/evaluation isolation, and exact inertness of the constructed graph under the selected configuration.

## Introduction
## Introduction

Multichannel electroencephalography (EEG) and electrocardiography (ECG) are structured measurements rather than interchangeable collections of univariate sequences. EEG channel labels encode electrode position and reference geometry, while ECG leads are distinct projections of cardiac electrical propagation. Diagnostic evidence may therefore occur in individual-channel morphology, simultaneous relationships, delayed coupling, or relative phase. Subject-independent evaluation is especially demanding because physiology, acquisition conditions, and class prevalence may vary between training and held-out subjects.

Let a recording be $X\in\mathbb{R}^{C\times T}$ with class $y\in\{0,\ldots,K-1\}$. For each cohort, the objective is to learn $f:\mathbb{R}^{C\times T}\rightarrow\Delta^{K-1}$ exclusively from that cohort's subject-disjoint training split. The evaluated recordings contain $C=12$ channels and $T=96$ samples, and an independent model is fitted for each cohort.

Transformers, patch encoders, adaptive graphs, and centralized token mechanisms provide expressive interaction models, but their learned structure can be difficult to estimate from modest cohort-specific samples. We investigate a complementary construction in which the relevant signal relationships are explicit. Channel-local temporal, spectral, and residual descriptors are combined with amplitude, zero-lag, signed-delay, and phase-based pairwise statistics. Uniform pooling represents common activity, while ordered channel and upper-triangular pair coordinates preserve lead semantics.

The contributions are fourfold. First, we specify an executable amplitude- and phase-aware representation with a verifiable raw dimension of 1,307 for the evaluated input shape. Second, every fitted quantity—including the relationship template, variance mask, standardization statistics, supervised feature ranking, class weights, priors, and classifier parameters—is estimated from training data only. Third, we establish theoretical properties of covariance shrinkage, phase coupling, probability normalization, and evaluation isolation, and prove that the constructed top-$k$ graph is inert when adaptive adjacency, message passing, and attention pooling are disabled. Fourth, we evaluate the method on five subject-disjoint EEG and ECG cohorts, report validation and test results, and distinguish observed component sensitivity from causal attribution.

## Related Work
## Related Work

PatchTST segments each univariate channel into temporal patches and shares encoder parameters across channel-independent sequences [7]. TimesNet maps temporal periodicities into two-dimensional representations to expose intra-period and inter-period variation [8]. iTransformer instead treats variates as tokens so that attention operates across variables [5]. These models were developed primarily for general time-series analysis or forecasting, but their tokenization choices are relevant to physiological signals.

Medical and biosignal models address channel structure more directly. BIOT tokenizes channel segments into a shared biosignal representation designed to accommodate heterogeneous channel sets, sequence lengths, and missing values [6]. Medformer combines cross-channel patching with multigranularity attention [4]. MedGNN learns multiresolution adaptive graphs and integrates difference attention with frequency-domain processing [3]. MedSpaformer combines token sparsification, multigranularity cross-channel encoding, and adaptive label representations for transfer across medical datasets [2].

CoTAR/TeCh argues that medical signals possess centralized structure and routes token interactions through a global core rather than unrestricted pairwise attention [1]. The present uniform mean is related to centralized aggregation, but it is not a CoTAR redistribution layer. It is supplemented by explicit identity-preserving channel and pair coordinates and classified by a small residual MLP. This distinction matters because the selected method does not perform graph propagation or record-dependent attention.

Federated transfer learning has also been applied to multi-subject EEG classification using covariance information and domain adaptation without centralizing raw recordings [9]. Our setting is not federated and performs no explicit domain adaptation; instead, it enforces cohort-local fitting and evaluates on held-out subjects. The two approaches address different aspects of inter-subject generalization.

## Methodology
## Methodology

### Signal normalization

For $X=(x_{ct})\in\mathbb{R}^{C\times T}$, channel $c$ is centered and root-mean-square normalized as

$$
\mu_c=\frac{1}{T}\sum_{t=1}^{T}x_{ct},\qquad u_{ct}=x_{ct}-\mu_c,
$$

$$
s_c=\sqrt{\frac{1}{T}\sum_{t=1}^{T}u_{ct}^{2}+10^{-8}},\qquad z_{ct}=\frac{u_{ct}}{s_c}.
$$

All calculations use 64-bit floating-point arithmetic.

### Channel descriptors

Each channel receives 15 descriptors. Eight temporal coordinates are the raw mean, $\log(1+s_c)$, median, interquartile range, 90th-to-10th percentile range, $T^{-1}\sum_tz_{ct}^{3}$, $T^{-1}\sum_tz_{ct}^{4}-3$, and $T^{-1}\sum_tz_{ct}\ell_t$, where $\ell_t$ is uniformly spaced from $-1$ to $1$.

Let $P_{cf}=|\operatorname{rFFT}(z_c)_f|^2$ and $F=\lfloor T/2\rfloor+1$. Three spectral regions use boundaries

$$
1,\quad \max(2,\lceil0.16F\rceil),\quad \max(3,\lceil0.40F\rceil),\quad F,
$$

subsequently clipped to valid indices while retaining at least one bin per region when possible. If $B_b$ is the resulting bin set, its feature is

$$
b_{cb}=\log\left(1+\sum_{f\in B_b}P_{cf}\right)-\log\left(1+\sum_{f=1}^{F-1}P_{cf}+10^{-8}\right).
$$

Four residual-morphology coordinates use a three-point smoother. For $T\geq3$,

$$
\widetilde z_{c1}=\frac{2z_{c1}+z_{c2}}{3},\quad
\widetilde z_{cT}=\frac{z_{c,T-1}+2z_{cT}}{3},
$$

$$
\widetilde z_{ct}=\frac{z_{c,t-1}+z_{ct}+z_{c,t+1}}{3},\qquad 1<t<T.
$$

For $T<3$, every smoother value equals the channel mean of $z_c$. With $r_{ct}=z_{ct}-\widetilde z_{ct}$ and $d_{ct}=z_{c,t+1}-z_{ct}$, the four coordinates are

$$
\sqrt{\frac{1}{T}\sum_{t=1}^{T}r_{ct}^{2}+10^{-8}},\qquad
\frac{1}{T-1}\sum_{t=1}^{T-1}|d_{ct}|,
$$

$$
\sqrt{\frac{1}{T-1}\sum_{t=1}^{T-1}d_{ct}^{2}+10^{-8}},\qquad
\max_t|r_{ct}|.
$$

For $T=1$, the difference array is defined as zero, so its mean absolute value is zero and its stabilized RMS is $10^{-4}$.

### Pairwise amplitude and delay structure

The covariance scale is the mean channel variance—not a temporal average over channels—plus the numerical stabilizer:

$$
v=\frac{1}{C}\sum_{c=1}^{C}s_c^2+10^{-8}.
$$

The normalized covariance and its diagonal shrinkage are

$$
S_{ij}=\frac{1}{Tv}\sum_{t=1}^{T}u_{it}u_{jt},
$$

$$
\widetilde S=(1-\alpha)S+\alpha\operatorname{diag}(S),\qquad \alpha=0.15.
$$

Zero-lag normalized cross-moments are

$$
R_{ij}=\operatorname{clip}_{[-1,1]}\left(\frac{1}{T}\sum_{t=1}^{T}z_{it}z_{jt}\right).
$$

For $\mathcal{L}=\{-8,-4,-2,0,2,4,8\}$, aligned sequences give

$$
L_{ij}^{(q)}=\operatorname{clip}_{[-1,1]}\left(\frac{1}{T-|q|}\sum_{t\in I_q}z_{it}z_{j,t+q}\right),
$$

where $I_q$ contains indices for which both samples exist. If $|q|\geq T$, the corresponding matrix is zero. These quantities are clipped cross-moments under full-record normalization, not aligned-segment Pearson correlations or causal estimates.

### Complex phase structure

For non-DC Fourier coefficient $Z_{cf}$, define

$$
Q_{cf}=\frac{Z_{cf}}{|Z_{cf}|+10^{-8}}.
$$

If the non-DC spectrum has $F'=F-1$ bins, three regions use boundaries $0$, $\max(1,\lceil0.16F'\rceil)$, $\max(2,\lceil0.40F'\rceil)$, and $F'$, clipped to valid nonempty ranges. Phase coupling is

$$
H_{ij}^{(b)}=\frac{1}{|B_b|}\sum_{f\in B_b}Q_{if}\overline{Q_{jf}}.
$$

Both $\operatorname{Re}H_{ij}^{(b)}$ and $\operatorname{Im}H_{ij}^{(b)}$ are retained. This is a complex unit-phasor average, not amplitude-normalized cross-spectral coherence.

### Relationship score and inactive graph

Define the covariance-derived score

$$
A_{ij}^{\mathrm{cov}}=\left|\frac{\widetilde S_{ij}}{\sqrt{\max(\widetilde S_{ii},10^{-8})}\sqrt{\max(\widetilde S_{jj},10^{-8})}+10^{-8}}\right|.
$$

The record-specific relationship score is

$$
G_{ij}=\frac{1}{4}\left(A_{ij}^{\mathrm{cov}}+|R_{ij}|+\frac{1}{7}\sum_{q\in\mathcal{L}}|L_{ij}^{(q)}|+\frac{1}{3}\sum_{b=1}^{3}|H_{ij}^{(b)}|\right),
$$

with $G_{ii}=0$. The cohort template is $\overline G=N_{\mathrm{tr}}^{-1}\sum_nG^{(n)}$ over training records only.

A top-$k$ graph with $k=4$ is constructed from $\overline G$: the four largest nonnegative values in each row are retained, the matrix is symmetrized by elementwise maximum, every diagonal entry is set to one, and rows are normalized with denominator lower-bounded by $10^{-8}$. The selected configuration disables sample-adaptive adjacency and message passing; the nominal two message-passing layers are therefore not executed. Attention pooling is also disabled, so this adjacency cannot influence the core representation.

### Uniform core and identity-preserving representation

Let $h_c\in\mathbb{R}^{15}$ be the local descriptor. Uniform weights $a_c=1/C$ yield

$$
g=\frac{1}{C}\sum_{c=1}^{C}h_c,\qquad \bar z_t=\frac{1}{C}\sum_{c=1}^{C}z_{ct}.
$$

The core contributes $g$, the mean, standard deviation, mean absolute first difference, and maximum absolute value of $\bar z$, and the magnitudes of non-DC Fourier bins 1 through 16 when available.

The raw representation additionally contains the fixed-template degree vector, each record's per-channel row mean and row standard deviation of $G$, all ordered channel descriptors, and upper-triangular pair coordinates. For every $i<j$, the pair coordinates comprise one value from $\widetilde S$, one from $R$, seven signed lag values, $\max_q|L_{ij}^{(q)}|$, and the real and imaginary parts of all three phase regions.

Let $P=C(C-1)/2$, let the number of lags be $L=7$, and let $B=\min(16,\lfloor T/2\rfloor)$. The raw dimension is

$$
D=15+4+B+3C+15C+(L+9)P.
$$

For $C=12$ and $T=96$, $D=15+4+16+36+180+16\times66=1307$. Because channel coordinates remain ordered, the representation is intentionally not invariant to arbitrary lead permutations. The template-degree block is identical for all records and is subsequently eliminated by variance filtering.

### Training-only scaling and supervised selection

For raw coordinate $j$, training mean $m_j$ and standard deviation $\sigma_j$ are calculated. Nonfinite coordinates and coordinates satisfying $\sigma_j\leq10^{-9}$ are discarded. The same training quantities transform both splits:

$$
\widehat\phi_{nj}=\operatorname{clip}_{[-12,12]}\left(\frac{\phi_{nj}-m_j}{\sigma_j}\right).
$$

If no coordinate survives, a single zero coordinate is supplied. Otherwise, when more than 256 valid coordinates remain, a Fisher-type score is calculated on the standardized and clipped training matrix:

$$
J_j=\frac{\sum_k n_k(\bar\phi_{kj}-\bar\phi_j)^2}{\sum_k\sum_{n:y_n=k}(\widehat\phi_{nj}-\bar\phi_{kj})^2+10^{-6}}.
$$

The 256 highest-scoring coordinates are retained and restored to their original coordinate order. Hence the classifier dimension is $d\leq256$.

### Class-balanced residual MLP

The classifier has a 24-unit tanh branch and a linear residual branch:

$$
h_n=\tanh(\widehat\phi_nW_1+b_1),
$$

$$
o_n=h_nW_2+\widehat\phi_nW_s+b_0,\qquad p_n=\operatorname{softmax}(o_n).
$$

If class $k$ contains $n_k$ examples, sample $n$ initially receives weight $1/\max(n_{y_n},1)$; weights are rescaled to sum to $N$. Full-batch weighted cross-entropy is optimized with an $L_2$ term whose gradients are $0.012W_1$, $0.012W_2$, and $0.012W_s$. Biases are not regularized.

The model uses 140 Adam updates, learning rate 0.018, $\beta_1=0.9$, $\beta_2=0.999$, bias correction, and denominator constant $10^{-8}$. Every parameter gradient, including bias gradients, is clipped elementwise to $[-5,5]$ before the Adam moment updates. Initialization is

$$
W_{1,ij}\sim\mathcal{N}(0,1/d),\quad W_{2,ij}\sim\mathcal{N}(0,0.02^2),\quad W_s=0,\quad b_1=0,
$$

and

$$
b_{0k}=\log\frac{n_k+0.5}{N+0.5K}.
$$

The base seed is 1729; cohort index $r$, beginning at zero in iteration order, uses seed $1729+1009r$. Softmax subtracts each row maximum, clips the shifted logits to $[-60,0]$, exponentiates, and normalizes using a denominator lower-bounded by $10^{-12}$. Final probabilities are lower-bounded by $10^{-12}$ and renormalized.

### Algorithm

```text
Input: training records Xtr, integer labels y, evaluation records Xev, K classes
Output: a finite K-class probability vector for every evaluation record

1. Validate nonempty compatible (N,C,T) arrays, finite signals, and labels in [0,K).
2. For each training record:
   a. Center and stabilized-RMS-normalize every channel.
   b. Compute 15 temporal, spectral, and residual-morphology descriptors per channel.
   c. Compute shrunk covariance, zero-lag cross-moments, seven signed lag matrices,
      and three complex unit-phasor matrices.
   d. Form the four-term relationship score G.
3. Average training scores to obtain the cohort template and construct its top-4 graph.
4. Construct training features with uniform core pooling, core summaries,
   ordered channel descriptors, and upper-triangular pair coordinates.
5. Apply Steps 2 and 4 to evaluation records while reusing only the training template.
6. From training features only, remove invalid or near-constant coordinates,
   standardize and clip both splits, and retain at most 256 coordinates by J_j.
7. Initialize the 24-unit residual MLP using seed 1729+1009r.
8. Perform 140 full-batch Adam updates on class-balanced cross-entropy.
9. Compute stable evaluation softmax values, floor them at 10^-12, and renormalize.
```

### Theoretical properties

**Proposition 1 (positive-semidefinite shrinkage).** Since $v>0$, $S=(Tv)^{-1}UU^\top$ is positive semidefinite. Its diagonal projection is also positive semidefinite. Because $\alpha=0.15\in[0,1]$, $\widetilde S=(1-\alpha)S+\alpha\operatorname{diag}(S)$ is a convex combination of positive-semidefinite matrices and is therefore positive semidefinite.

**Proposition 2 (bounded phase coordinates).** The stabilized phasor satisfies $|Q_{cf}|\leq1$. The triangle inequality gives

$$
|H_{ij}^{(b)}|\leq\frac{1}{|B_b|}\sum_{f\in B_b}|Q_{if}\overline{Q_{jf}}|\leq1.
$$

Thus both real and imaginary phase coordinates lie in $[-1,1]$.

**Proposition 3 (valid probabilities).** The stabilized softmax yields finite nonnegative values with unit row sum. Flooring and renormalizing preserve finiteness, strict positivity, and unit sum, so every output belongs to $\Delta^{K-1}$.

**Proposition 4 (evaluation isolation).** The relationship template, validity mask, scaling parameters, Fisher scores, class weights, priors, and network parameters depend exclusively on training records and labels. Evaluation records are processed with these frozen quantities and never enter a fitted statistic.

**Proposition 5 (graph inertness).** With sample-adaptive adjacency disabled, every record receives the same template graph. With message passing disabled, adjacency is never applied to channel descriptors. With attention disabled, core weights remain $1/C$ and do not depend on graph degree. The only template-dependent raw feature is the identical degree vector, which is removed because its training variance is at most the $10^{-9}$ threshold. Consequently, changing top-$k$ or the nominal number of message-passing layers cannot change predictions in this configuration.

### Complexity

For one record, channel FFTs cost $O(CT\log T)$. Covariance, zero-lag, lagged, and phase matrices cost $O((L+1)C^2T)$ for $L=7$. Feature extraction therefore costs

$$
O(CT\log T+LC^2T)
$$

time and $O(CT+LC^2+D)$ working space per record, excluding vectorized batch storage. Processing $N$ records simultaneously can materialize $O(N(CT+LC^2+D))$ values.

Scaling and coordinate scoring cost $O(ND)$ time and storage. With $d\leq256$, hidden width $H_m=24$, $K$ classes, and $E=140$ updates, classifier training costs

$$
O\left(EN(dH_m+H_mK+dK)\right)
$$

time and $O(N(d+H_m)+dH_m+H_mK+dK)$ space. The $O(C^2)$ pair representation is modest for 12 channels but can dominate for high-density EEG.

## Experiments
## Experiments

### Protocol and metric

Evaluation uses five subject-disjoint cohorts: APAVA EEG Alzheimer classification, ADFTD frontotemporal classification, TDBrain asymmetry, PTB-XL 12-lead ECG, and epilepsy spike-wave classification. Every supplied recording contains 12 channels and 96 samples. A separate model is trained for each cohort; fitted quantities are not transferred between cohorts.

The primary quantity is named `mse` by the protocol but is not mean squared error. For cohort $d$,

$$
s_d=0.50F_{1,d}^{\mathrm{macro}}+0.35\operatorname{BA}_d+0.15\operatorname{AUROC}_d,
$$

and for five cohorts,

$$
\operatorname{mse}=1-\frac{1}{5}\sum_{d=1}^{5}s_d.
$$

Lower mse is better. Macro-F1, balanced accuracy, and one-vs-rest AUROC are averaged across cohorts.

### Validation results

| Method | mse (lower) | Macro-F1 | Balanced accuracy | AUROC |
|---|---:|---:|---:|---:|
| PatchTST | 0.445789 | 0.5332 | 0.5400 | 0.6575 |
| iTransformer | 0.177190 | 0.8134 | 0.8133 | 0.8762 |
| Medformer | 0.406209 | 0.5797 | 0.5800 | 0.6731 |
| CoTAR/TeCh | 0.271261 | 0.7119 | 0.7133 | 0.8209 |
| Uniform-Core Phase–Covariance | **0.042252** | **0.9529** | **0.9533** | **0.9843** |

The observed mse reduction relative to the strongest supplied validation comparator, iTransformer, is 0.134938. The supplied cohort-paired 95% $t$ half-width is 0.158566, so the corresponding interval crosses zero. Reductions relative to PatchTST, Medformer, and CoTAR/TeCh are 0.403537, 0.363957, and 0.229009, with respective half-widths 0.085108, 0.138729, and 0.135290. These five-cohort intervals are descriptive because the cohorts are few and clinically heterogeneous.

| Validation cohort | Macro-F1 | Balanced accuracy | AUROC | Composite loss |
|---|---:|---:|---:|---:|
| APAVA EEG Alzheimer | 1.0000 | 1.0000 | 1.0000 | 0.000000 |
| ADFTD frontotemporal | 1.0000 | 1.0000 | 1.0000 | 0.000000 |
| TDBrain asymmetry | 1.0000 | 1.0000 | 1.0000 | 0.000000 |
| PTB-XL 12-lead ECG | 0.8984 | 0.9000 | 0.9813 | 0.088630 |
| Epilepsy spike-wave | 0.8661 | 0.8667 | 0.9400 | 0.122631 |

The recorded runtime for all five validation cohorts was 204.1 ms. Hardware, peak memory, warm-up policy, and timing repetitions were not recorded, so this number is not a portable speed benchmark.

### Test results

| Method | mse (lower) | Macro-F1 | Balanced accuracy | AUROC |
|---|---:|---:|---:|---:|
| PatchTST | 0.401767 | 0.5878 | 0.5933 | 0.6445 |
| iTransformer | 0.193418 | 0.7954 | 0.7967 | 0.8670 |
| Medformer | 0.406806 | 0.5760 | 0.5767 | 0.6891 |
| CoTAR/TeCh | 0.273426 | 0.7085 | 0.7067 | 0.8332 |
| Uniform-Core Phase–Covariance | **0.045137** | **0.9496** | **0.9500** | **0.9838** |

| Test cohort | Macro-F1 | Balanced accuracy | AUROC | Composite loss |
|---|---:|---:|---:|---:|
| APAVA EEG Alzheimer | 1.0000 | 1.0000 | 1.0000 | 0.000000 |
| ADFTD frontotemporal | 0.9667 | 0.9667 | 0.9975 | 0.028708 |
| TDBrain asymmetry | 1.0000 | 1.0000 | 1.0000 | 0.000000 |
| PTB-XL 12-lead ECG | 0.8988 | 0.9000 | 0.9813 | 0.088403 |
| Epilepsy spike-wave | 0.8825 | 0.8833 | 0.9400 | 0.108575 |

Test mse is 0.002885 higher than validation mse. Relative to iTransformer, the strongest supplied test comparator, the observed reduction is 0.148281 with a supplied paired 95% $t$ half-width of 0.149936. The recorded five-cohort test runtime was 207.5 ms.

### Component ablations

Most component removals use an attention-pooled, no-message-passing reference. The selected endpoint differs from that reference by using uniform pooling. The results therefore measure local sensitivity and do not establish additive causal contributions to the final endpoint.

| Configuration | mse (lower) | Macro-F1 | Balanced accuracy | AUROC | Delta mse from attention reference |
|---|---:|---:|---:|---:|---:|
| Attention-core reference | 0.039239 | 0.9564 | 0.9567 | 0.9850 | 0.000000 |
| Remove shrunk covariance | 0.047904 | 0.9465 | 0.9467 | 0.9833 | +0.008665 |
| Remove signed lag block | 0.059470 | 0.9332 | 0.9333 | 0.9818 | +0.020232 |
| Remove complex phase block | 0.054465 | 0.9396 | 0.9400 | 0.9783 | +0.015226 |
| Uniform core, selected method | 0.042252 | 0.9529 | 0.9533 | 0.9843 | +0.003013 |
| Remove channel identity | 0.113677 | 0.8771 | 0.8767 | 0.9395 | +0.074438 |

Within the attention-reference context, removing channel identity produces the largest degradation, followed by removal of signed lag and complex phase coordinates; covariance removal also worsens the primary loss. Attention pooling improves validation mse by 0.003013 relative to uniform pooling. Uniform pooling is retained because it removes record-dependent attention, yields a simpler specification, and makes the constructed graph provably irrelevant. Each row is a single seeded run, so interactions and initialization variability are not resolved.

## Limitations
## Limitations

The evaluation description does not provide subject counts, record counts, class distributions, acquisition sites, native sampling rates, preprocessing filters, resampling rules, window construction, missing-channel handling, or the aggregation of multiple recordings from one subject. Perfect scores on several cohorts therefore lack the denominators and uncertainty estimates needed for clinical interpretation. Primary dataset citations were also unavailable in the supplied bibliography.

Although the data are described as subject-disjoint and a separate split is reported as test, the available protocol does not document the split construction sufficiently for an external audit. Development involved repeated validation measurements. Publication-level generalization claims would require a prospectively locked subject-level test set or nested subject-level resampling with an auditable separation between model selection and final evaluation.

The selected model and ablations are single seeded runs despite stochastic MLP initialization. The paired intervals use only five heterogeneous cohorts and cannot replace repeated-seed, subject-level, or hierarchical bootstrap uncertainty. Calibration error, threshold stability, decision-curve utility, subgroup performance, distribution shift, and patient-level harms were not evaluated.

Most component removals are not endpoint-matched to the final uniform-core configuration: covariance, lag, phase, and channel-identity removals were measured around an attention-pooled reference. Interactions among pooling, pair descriptors, channel identity, feature selection, and classifier initialization consequently remain unresolved. The fixed shrinkage value $\alpha=0.15$, seven sample-index lags, three fractional frequency regions, feature cap 256, and 24-unit classifier were not supported by comprehensive sensitivity analyses.

Lag descriptors are clipped cross-moments under full-record normalization rather than aligned-segment Pearson correlations and do not imply causal direction. The spectral statistic is a unit-phasor average rather than conventional coherence. No tapering, spectral smoothing, artifact rejection, or stationarity test is performed. Sample-index lags and fractional spectral regions have no uniform physiological interpretation unless sampling frequencies are reported and harmonized.

The method assumes a fixed, semantically ordered channel set. It does not impute missing leads, reconcile montage changes, accept arbitrary channel permutations, or directly handle variable-length or missing-sample inputs. Pair extraction and raw feature dimension scale quadratically with channel count, which may be expensive for high-density EEG. Finally, because sample-adaptive adjacency and message passing are disabled, the reported results provide no evidence for graph propagation. The selected method is properly characterized as an explicit phase–covariance feature model with uniform core pooling and a residual MLP, not as an active graph neural network.

## References
- Decentralized Attention Fails Centralized Signals: Rethinking Transformers for Medical Time Series. DOI: 10.48550/arXiv.2602.18473
- MedSpaformer: a Transferable Transformer with Multi-granularity Token Sparsification for Medical Time Series Classification. DOI: 10.48550/arXiv.2503.15578
- MedGNN: Towards Multi-resolution Spatiotemporal Graph Learning for Medical Time Series Classification. DOI: 10.48550/arXiv.2502.04515
- Medformer: A Multi-Granularity Patching Transformer for Medical Time-Series Classification. DOI: 10.48550/arXiv.2405.19363
- iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. DOI: 10.48550/arXiv.2310.06625
- BIOT: Cross-data Biosignal Learning in the Wild. DOI: 10.48550/arXiv.2305.10351
- A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. DOI: 10.48550/arXiv.2211.14730
- TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. DOI: 10.48550/arXiv.2210.02186
- A Multi-Channel Spatial-Temporal Transformer Model for Traffic Flow Forecasting. DOI: 10.48550/arXiv.2405.06266
- Time series aggregation for optimization: One-size-fits-all?. DOI: 10.48550/arXiv.2206.03186
- Clustering Multivariate Time Series using Energy Distance. DOI: 10.48550/arXiv.2303.14295
- Neural Channel Knowledge Map Assisted Scheduling Optimization of Active IRSs in Multi-User Systems. DOI: 10.48550/arXiv.2508.07009
- Analyzing DISH for Multi-Channel MAC Protocols in Wireless Networks. DOI: 10.48550/arXiv.1411.6749
- Unveiling the Heart-Brain Connection: An Analysis of ECG in Cognitive Performance. DOI: 10.48550/arXiv.2601.01424
- Federated Transfer Learning for EEG Signal Classification. DOI: 10.48550/arXiv.2004.12321

## Appendix A: Complete Experimental Trajectory Manifest

| Experiment | mse |
|---|---|
| baseline_source | 0.271260766 |
| baseline_subset | 0.195973313 |
| baseline_full | 0.271260766 |
| initial_subset | 0.491754076 |
| seed0_subset | 0.023997644 |
| seed0_full | 0.056500575 |
| evolved0_subset | 0.049138916 |
| evolved0_full | 0.080210988 |
| seed1_subset | 0.419288165 |
| evolved1_subset | 0.049980752 |
| evolved1_full | 0.142312742 |
| ablation0 | 0.062376425 |
| ablation1 | 0.088953168 |
| ablation2 | 0.065885884 |
| ablation3 | 0.059539548 |
| ablation4 | 0.053335095 |
| pruned | 0.053335095 |
| pruned_ablation0 | 0.053619017 |
| pruned_ablation1 | 0.056202795 |
| pruned_ablation2 | 0.062639607 |
| pruned_ablation3 | 0.056616875 |
| pruned_ablation4 | 0.039238931 |
| pruned_r1 | 0.039238931 |
| pruned_r1_ablation0 | 0.047903638 |
| pruned_r1_ablation1 | 0.059470480 |
| pruned_r1_ablation2 | 0.054464569 |
| pruned_r1_ablation3 | 0.042252110 |
| pruned_r1_ablation4 | 0.113676612 |
| pruned_r2 | 0.042252110 |
| rebuttal0 | 0.084453760 |
| sens_0_1 | 0.039238931 |
| final_test | 0.045137217 |
