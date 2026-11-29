# TeCh: Core Token Aggregation for Multi-Channel Medical Time-Series Classification

## 1. Problem Formulation

Subject-independent multi-channel medical time-series (MedTS) classification predicts clinical diagnostic categories from $C$-lead physiological recordings $X \in \mathbb{R}^{C \times T}$ (multi-lead EEG and 12-lead ECG) evaluated on held-out subjects (`TimesNet`, `arXiv:2210.02186`; `PatchTST`, `arXiv:2211.14730`; `BIOT`, `arXiv:2305.10351`; `iTransformer`, `arXiv:2310.06625`; `Medformer`, `arXiv:2405.19363`; `MedGNN`, `arXiv:2502.04515`; `MedSpaformer`, `arXiv:2503.15578`; `TeCh`, `Yu et al., ICLR 2026 Oral`, `arXiv:2602.18473`).

For each clinical cohort, the model receives subject-disjoint training recordings $X_{\text{train}} \in \mathbb{R}^{N_{\text{tr}} \times C \times T}$ with labels $y_{\text{train}} \in \{0, \dots, K-1\}^{N_{\text{tr}}}$ and predicts class probability distributions $P \in \Delta^{K-1}$ for evaluation recordings $X_{\text{eval}} \in \mathbb{R}^{N_{\text{ev}} \times C \times T}$.

## 2. Baseline Method (`model.py`)

`model.py` implements Core Token Aggregation-Redistribution (`CoTAR / TeCh`, `arXiv:2602.18473`). Each recording channel is z-score normalized over time and segmented into non-overlapping temporal patches $U_c \in \mathbb{R}^{M \times L_p}$ ($L_p = 16$). Channels are aggregated into a centralized core token $\bar{U} = \frac{1}{C} \sum_{c=1}^C U_c$ and redistributed via channel residuals $R_c = U_c - \bar{U}$. Feature extraction concatenates temporal mean and standard deviation of $\bar{U}$, low-frequency Fourier magnitude spectra of the centralized signal and mean channel spectrum, and per-channel residual energy and patch dispersion statistics. Features are standardized on the training split and classified via a ridge-regularized linear model with label smoothing followed by row-wise softmax.

## 3. Evaluation Metrics

Models are evaluated across five subject-disjoint multi-channel EEG/ECG cohorts (`apava_eeg_alzheimer`, `adftd_frontotemporal`, `tdbrain_asymmetry`, `ptbxl_12lead_ecg`, and `epilepsy_spike_wave`, $C = 12$, $T = 96$), reporting `macro_f1`, `balanced_accuracy`, one-vs-rest `auroc`, and primary loss `mse = 1.0 - (0.50 * macro_f1 + 0.35 * balanced_accuracy + 0.15 * auroc)`.
