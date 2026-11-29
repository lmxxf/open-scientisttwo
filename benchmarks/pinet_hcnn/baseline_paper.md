# $\Pi\text{net}$: Hard-Constrained Neural Network Projection Layers

## 1. Problem Formulation

Hard-constrained neural network layers enforce linear equality and box constraints directly inside the forward pass (`OptNet`, `arXiv:1703.00443`; `OSQP`, `arXiv:1711.08013`; `Differentiable MPC`, `arXiv:1810.13400`; `CvxpyLayers`, `arXiv:1910.12430`; `DC3`, `arXiv:2104.12225`; $\Pi\text{net}$, `Grontas et al., ICLR 2026`, `arXiv:2508.10480`).

Given a context vector $q \in \mathbb{R}^d$, each instance solves the strongly convex constrained optimization problem:
$$\min_{y \in \mathbb{R}^d} J(y; q) = \frac{1}{2} y^\top Q y + q^\top y + \alpha \sum_{i=1}^d \sin(y_i) \quad \text{s.t.} \quad M y = b, \;\; l \le y \le u,$$
where $Q \in \mathbb{S}_{++}^d$, $M \in \mathbb{R}^{m \times d}$ has full row rank, and $\alpha \ge 0$ satisfies $\lambda_{\min}(Q) - \alpha \sin(\max(\|l\|_\infty, \|u\|_\infty)) > 0$.

## 2. Baseline Method (`model.py`)

Following lifted operator-splitting projection formulations (`arXiv:2508.10480`), `model.py` implements Cached Lifted Douglas-Rachford splitting. It introduces an auxiliary variable $s \in \mathbb{R}^d$ to form $z = (y, s) \in \mathbb{R}^{2d}$ on the coupled affine subspace $A z = (b, 0)$ with
$$A = \begin{bmatrix} M & 0 \\ I_d & -I_d \end{bmatrix}.$$
The affine projection factor $P = A^\top (A A^\top)^{-1}$ is precomputed and cached per operator $(M, d)$. Over $K$ iterations with step size $\eta > 0$, the update computes
$$x_k = (z_{k,y},\; \operatorname{clip}(z_{k,s}, l, u)), \quad v_k = 2 x_k - z_k - \eta \begin{bmatrix} Q x_{k,y} + q + \alpha \cos(x_{k,y}) \\ 0 \end{bmatrix},$$
$$p_k = v_k - P (A v_k - (b, 0)), \quad z_{k+1} = z_k + p_k - x_k,$$
and returns $p_{K,y}$.

## 3. Evaluation Metrics

Evaluation covers constrained problem instances across `dc_opf_grid`, `manipulator_wrench`, and `conservation_flow` ($d \in \{36, 72, 108, 144\}$ in full mode). Metrics reported are mean relative objective suboptimality `rs_mean`, maximum equality and box constraint violations `eq_cv_max`, `box_cv_max`, `cv_max`, primal-dual KKT stationarity residual `kkt_certified_residual_max`, mean inference latency `solve_time_ms`, and the primary scalar loss `mse = rs_mean + 50.0 * cv_max + 0.05 * solve_time_ms` (with an infeasibility penalty when `cv_max > 1e-2`).
