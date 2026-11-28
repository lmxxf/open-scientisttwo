# TS-RAG: Retrieval-Augmented Multi-Horizon Time-Series Forecasting (Baseline Summary)

## 1. Problem Formulation and Related Literature

Multi-horizon time-series forecasting predicts a future trajectory $y \in \mathbb{R}^H$ ($H = 24$) from a historical lookback window $x \in \mathbb{R}^L$ ($L = 64$). Representative paradigms include linear decomposition (`DLinear`, `arXiv:2205.13504`), patching and variate-token transformers (`Informer` `arXiv:2103.14200`, `PatchTST` `arXiv:2211.14730`, `TimesNet` `arXiv:2210.02186`, `iTransformer` `arXiv:2310.06625`), retrieval-augmented forecasting (`MQRetNN` `arXiv:2207.10517`, `TS-RAG` `Ning et al., NeurIPS 2025`, `arXiv:2503.07649`, `arXiv:2606.14941`, `arXiv:2608.06223`), and spectral/kernel retrieval models (`arXiv:2502.15900`, `arXiv:2608.06748`, `arXiv:2609.03937`).

Given a query window $x \in \mathbb{R}^L$ and a historical memory bank $\mathcal{M} = \{(k_i, v_i)\}_{i=1}^N \subset \mathbb{R}^L \times \mathbb{R}^H$, retrieval-augmented forecasters leverage historical pattern analogs alongside direct lookback continuation.

## 2. Baseline Vanilla TS-RAG Forecaster (`model.py`)

Following `TS-RAG` (`arXiv:2503.07649`), the baseline applies instance z-score normalization $\tilde{x} = (x - \mu_x)/\sigma_x$ to the query and bank keys, retrieves the top-$K$ historical trajectories by time-domain cosine similarity, averages their normalized future values, rescales back by $(\mu_x, \sigma_x)$, and blends the retrieved trajectory with a linear lookback extrapolation.

## 3. Benchmark Suites and Evaluation Metrics

`eval.py` evaluates 42 multi-horizon series across 7 non-stationary benchmark channels (`ETTh1_Thermal`, `ETTm1_Load`, `Weather_Barometric`, `Electricity_Grid`, `Traffic_Flow`, `Exchange_Drift`, `Solar_Harmonic`), reporting `mse`, `mae`, Fourier `spectral_l2_error`, `trend_drift_error`, paired Student-$t$ 95% confidence intervals against `Vanilla TS-RAG`, `DLinear`, `TimesNet-FFT`, and `MQRetNN-kNN`, and noise robustness sweeps.
