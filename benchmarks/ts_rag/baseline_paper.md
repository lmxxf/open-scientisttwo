# TS-RAG: Retrieval-Augmented Multi-Horizon Time-Series Forecasting

## 1. Problem Formulation

Multi-horizon time-series forecasting predicts a future trajectory $y \in \mathbb{R}^H$ ($H = 24$) from a historical lookback window $x \in \mathbb{R}^L$ ($L = 64$) alongside a historical memory bank $\mathcal{M} = \{(k_i, v_i)\}_{i=1}^N \subset \mathbb{R}^L \times \mathbb{R}^H$ (`Informer`, `arXiv:2103.14200`; `DLinear`, `arXiv:2205.13504`; `MQRetNN`, `arXiv:2207.10517`; `TimesNet`, `arXiv:2210.02186`; `PatchTST`, `arXiv:2211.14730`; `iTransformer`, `arXiv:2310.06625`; `arXiv:2502.15900`; `TS-RAG`, `Ning et al., NeurIPS 2025`, `arXiv:2503.07649`).

## 2. Baseline Method (`model.py`)

`model.py` implements Vanilla TS-RAG (`arXiv:2503.07649`). Given a query lookback window $x \in \mathbb{R}^L$, it applies window z-score normalization $\tilde{x} = (x - \mu_x) / \sigma_x$ and $\tilde{k}_i = (k_i - \mu_{k_i}) / \sigma_{k_i}$, selects the top-$K$ bank entries $\mathcal{I}_K$ by cosine similarity $\langle \tilde{k}_i, \tilde{x} \rangle / (\|\tilde{k}_i\|_2 \|\tilde{x}\|_2)$, and rescales their averaged normalized horizons back to the query scale:
$$\hat{y}_{\text{ret}} = \mu_x + \sigma_x \frac{1}{K} \sum_{i \in \mathcal{I}_K} \frac{v_i - \mu_{k_i}}{\sigma_{k_i}}.$$
In parallel, ordinary least squares fits a linear trend $\hat{y}_{\text{lin}}(t) = \hat{\beta}_0 + \hat{\beta}_1 t$ over $t \in \{0, \dots, L-1\}$, extrapolates it to $t \in \{L, \dots, L+H-1\}$, and returns the convex combination $\hat{y} = \alpha \hat{y}_{\text{ret}} + (1 - \alpha) \hat{y}_{\text{lin}}$ ($\alpha = 0.7$).

## 3. Evaluation Metrics

Evaluation covers multi-horizon series across seven non-stationary channels (`ETTh1_Thermal`, `ETTm1_Load`, `Weather_Barometric`, `Electricity_Grid`, `Traffic_Flow`, `Exchange_Drift`, and `Solar_Harmonic`), reporting standard mean squared error (`mse`) and mean absolute error (`mae`).
