# $\Pi\text{net}$: Optimizing Hard-Constrained Neural Networks with Orthogonal Projection Layers (Baseline Summary)

## 1. Problem Formulation and Related Literature

Embedding exact equality and inequality constraints into neural network prediction layers is studied across differentiable optimization and physics-constrained learning, including OptNet (`arXiv:1703.00443`), Differentiable MPC (`arXiv:1810.13400`), CvxpyLayers (`arXiv:1910.12430`), DC3 (`arXiv:2104.12225`), hard-constrained physics-informed neural networks (`arXiv:2102.04626`, `arXiv:2601.06244`), post-hoc active-set differentiation `dQP` (`arXiv:2410.06324`), partly smooth active-set methods (`arXiv:1902.00724`, `arXiv:2212.02748`), OSQP/ADMM splitting (`arXiv:1711.08013`), and $\Pi\text{net}$ (`Grontas et al., ICLR 2026`, `arXiv:2508.10480`).

Given a context-dependent parameter vector $q \in \mathbb{R}^d$, each forward pass solves the strongly convex constrained program:
$$\min_{y \in \mathbb{R}^d} J(y; q) = \frac{1}{2} y^\top Q y + q^\top y + \alpha \sum_{i=1}^d \sin(y_i) \quad \text{s.t.} \quad M y = b, \;\; l \le y \le u,$$
where $Q \in \mathbb{S}_{++}^d$, $M \in \mathbb{R}^{m \times d}$ has full row rank, and $\alpha \ge 0$ satisfies $\lambda_{\min}(Q) - \alpha \sin(\max(\|l\|_\infty, \|u\|_\infty)) > 0$.

## 2. Baseline Lifted Douglas–Rachford Projection Layer (`model.py`)

Following operator-splitting projection formulations (`arXiv:2508.10480`), the baseline lifts $y \in \mathbb{R}^d$ with auxiliary box variable $s \in \mathbb{R}^d$ into $z = (y, s) \in \mathbb{R}^{2d}$ under the coupled affine subspace $A z = (b, 0)$ with $A = \begin{bmatrix} M & 0 \\ I_d & -I_d \end{bmatrix}$. At each iteration $k = 1, \dots, K$, the baseline applies box clipping to $s$, evaluates the forward objective gradient $\nabla_y J(y) = Q y + q + \alpha \cos(y)$, reflects, and projects onto the affine subspace via $v - A^\top (A A^\top)^{-1}(A v - (b, 0))$.

## 3. Benchmark Suites and Evaluation Metrics

Instances span three constrained optimization domains (`dc_opf_grid`, `manipulator_wrench`, and `conservation_flow`) across dimensions $d \in \{36, 72, 108, 144\}$ and stress-scaling up to $d = 256$. Evaluation measures relative objective suboptimality `rs_mean`, maximum constraint violation `cv_max`, primal-dual KKT stationarity residual, wall-clock inference latency `solve_time_ms`, composite loss `mse = rs_mean + 50*cv_max + 0.05*solve_time_ms`, implicit backward differentiation accuracy/runtime, and comparisons against Cached Douglas–Rachford and Sequential Quadratic ADMM (`SQP-ADMM`).
