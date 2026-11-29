# High-Dimensional Quality-Diversity Black-Box Optimization

## 1. Problem Formulation

Quality-Diversity (QD) optimization seeks an archive $\mathcal{A}$ of high-performing solutions covering a discretized 2D behavior descriptor space $\mathcal{G} \subset [-1, 1]^2$ (`CVT-MAP-Elites`, `arXiv:1610.05729`; `CMA-ME`, `arXiv:1912.02400`; `MAP-Elites`, `arXiv:2009.08438`; `CMA-MAE`, `arXiv:2205.10752`; `sep-CMA-MAE` and `LM-MA-MAE`, `arXiv:2210.02622`; `Multi-Task MAP-Elites`, `arXiv:2305.01264`; `DMSQD`, `Tjanaka et al., ICLR 2026`, `arXiv:2601.01082`).

Each black-box query `task['evaluate_fn'](X)` evaluates a batch $X \in \mathbb{R}^{N \times d}$ within box bounds $[l, u]^d = [-2.5, 2.5]^d$, returning scalar qualities $f(x_i) \in (0, 1]$ and 2D behavior descriptors $b(x_i) \in [-1, 1]^2$, subject to a hard evaluation budget $T_{\text{gen}} \times B$. On a $g \times g$ grid, the normalized QD-Score and loss are
$$\operatorname{QD}(\mathcal{A}) = \frac{1}{g^2} \sum_{e \in \mathcal{G}} \max_{x \in \mathcal{A}_e} f(x), \qquad \text{mse} = 1 - \operatorname{QD}(\mathcal{A}),$$
where unoccupied cells contribute $0$.

## 2. Baseline Method (`model.py`)

`model.py` implements Separable Covariance Matrix Adaptation MAP-Annealing (`sep-CMA-MAE`, `arXiv:2210.02622`). It maintains a search mean $m \in \mathbb{R}^d$, diagonal variance vector $c \in \mathbb{R}_+^d$, true archive scores $A_q \in \mathbb{R}^{g \times g}$, and soft acceptance thresholds $T_q \in \mathbb{R}^{g \times g}$ initialized at $0$. At each generation, $B$ candidates $x_i = \operatorname{clip}(m + \sigma \sqrt{c} \odot z_i, l, u)$ with $z_i \sim \mathcal{N}(0, I_d)$ are evaluated and ranked by soft improvement $\Delta_i = f(x_i) - T_q[e_i]$. Whenever $f(x_i) > T_q[e_i]$, the threshold updates via $T_q[e_i] \leftarrow (1 - \alpha_a) T_q[e_i] + \alpha_a f(x_i)$ with $\alpha_a = 0.05$. If the top improvement is positive, log-rank weights over the top $\mu = \lfloor B/2 \rfloor$ candidates update $m$ and $c$; otherwise the emitter restarts from a uniform point in $[0.32 l, 0.32 u]^d$ with $c = \mathbf{1}$.

## 3. Evaluation Metrics

Evaluation covers 16 black-box QD tasks in full mode ($d \in \{24, 36, 48, 64\}$, $g = 14$, $T_{\text{gen}} = 34$, $B = 28$). All returned archive solutions `archive_x` are independently re-evaluated by the held-out oracle to report `mse = 1.0 - normalized_qd_score`, `normalized_qd_score`, `coverage_ratio`, and `mean_elite_quality`.
