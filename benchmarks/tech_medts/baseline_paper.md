# TeCh: Centralized Core Token Aggregation for Multi-Channel Medical Time-Series Classification (Baseline Summary)

## 1. Problem Formulation and Related Literature

Subject-independent multi-channel medical time-series (MedTS) classification predicts clinical diagnostic states from $C$-lead physiological recordings $X \in \mathbb{R}^{C \times T}$ (such as multi-lead EEG and 12-lead ECG) evaluated on held-out subjects. Prior architectures include channel-independent patching (`PatchTST`, `arXiv:2211.14730`), temporal 2D-variation modeling (`TimesNet`, `arXiv:2210.02186`), decentralized variate-token attention (`iTransformer`, `arXiv:2310.06625`), cross-data biosignal transformers (`BIOT`, `arXiv:2305.10351`), multi-granularity cross-channel patching (`Medformer`, `arXiv:2405.19363`; `MedSpaformer`, `arXiv:2503.15578`), graph/state-space MedTS models (`MedGNN`, `arXiv:2502.04515`; `MedMamba`, `arXiv:2605.05214`), and `TeCh` (*Decentralized Attention Fails Centralized Signals: Rethinking Transformers for Medical Time Series*, `Yu et al., ICLR 2026 Oral`, `arXiv:2602.18473`).

## 2. Baseline Core Token Aggregation–Redistribution (`CoTAR / TeCh`, `model.py`)

Following `TeCh` (`arXiv:2602.18473`), the baseline applies per-channel z-score normalization, segments each of the $C$ channels into non-overlapping temporal patches of length $L_p$, aggregates channels into a centralized core proxy representation $\bar{U} = \frac{1}{C} \sum_{c=1}^C U_c$ in $O(C \cdot T)$ complexity, computes channel-redistribution residuals $U_c - \bar{U}$, summarizes core temporal statistics and per-channel residual energies, standardizes features on the training cohort, and fits a ridge-regularized linear classifier with label smoothing to predict class probabilities on held-out subjects.

## 3. Benchmark Suites and Evaluation Metrics

The benchmark evaluates subject-disjoint classification across 5 multi-channel clinical EEG/ECG cohorts ($C = 12, T = 96$): `apava_eeg_alzheimer`, `adftd_frontotemporal` (3-class), `tdbrain_asymmetry`, `ptbxl_12lead_ecg` (3-class), and `epilepsy_spike_wave`. Evaluation reports composite loss `mse = 1 - (0.50*macro_f1 + 0.35*balanced_accuracy + 0.15*auroc)`, `Macro-F1`, `Balanced Accuracy`, multi-class `AUROC`, and paired comparisons against `PatchTST`, `iTransformer`, `Medformer`, and regularization-tuned `CoTAR / TeCh`.
