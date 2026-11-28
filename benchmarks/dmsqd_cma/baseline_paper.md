# High-Dimensional Quality-Diversity Black-Box Optimization (DMSQD Benchmark Summary)

## 1. Problem Formulation and Related Literature

Quality-Diversity (QD) optimization algorithms discover an archive $\mathcal{A}$ of high-performing solutions spanning a discretized behavior descriptor space $\mathcal{G} \subset [-1, 1]^2$. Representative methods include `MAP-Elites` (`arXiv:2009.08438`), `CVT-MAP-Elites` (`arXiv:1610.05729`), `Multi-Emitter MAP-Elites` (`arXiv:2007.05352`), `Multi-Task MAP-Elites` (`arXiv:2305.01264`), `CMA-ME` (`arXiv:1912.02400`), `CMA-MEGA` (`arXiv:2106.03894`), `CMA-MAE` (`arXiv:2205.10752`), scalable `sep-CMA-MAE` and `LM-MA-MAE` (`arXiv:2210.02622`), surrogate-assisted QD (`arXiv:2112.03534`, `arXiv:2211.12610`), and `DMSQD` (`Tjanaka et al., ICLR 2026`, `arXiv:2601.01082`).

Given black-box oracle evaluations returning scalar quality $f(x) \in [0, 1]$ and 2D behavior descriptor $b(x) \in [-1, 1]^2$ for $x \in \mathbb{R}^d$ under a fixed budget of $T_{\text{gen}} \times B$ evaluations, the objective maximizes the normalized archive QD-Score:
$$\operatorname{QD}(\mathcal{A}) = \frac{1}{|\mathcal{G}|} \sum_{e \in \mathcal{G}} \max_{x \in \mathcal{A}_e} f(x), \qquad \mathcal{L}_{\text{QD}}(\mathcal{A}) = 1 - \operatorname{QD}(\mathcal{A}),$$
where empty cells contribute $0$ to $\operatorname{QD}(\mathcal{A})$.

## 2. Baseline MAP-Elites Optimizer (`model.py`)

The baseline initializes the first generation uniformly over $[-1.2, 1.2]^d$ and, in each subsequent generation, samples parent elites uniformly at random from currently occupied archive cells, applies isotropic Gaussian mutation $x' = x + \mathcal{N}(0, \sigma^2 I_d)$, evaluates candidates via `evaluate_candidates(X, task)`, maps descriptors to $g \times g$ grid cells via `archive_cell_indices(desc, g)`, and retains the highest-quality elite per cell.

## 3. Benchmark Suites and Evaluation Metrics

The benchmark comprises 16 black-box QD tasks across dimensions $d \in \{24, 36, 48, 64\}$ on a $14 \times 14$ archive ($T_{\text{gen}} = 34$, $B = 28$, budget $= 952$ evaluations) covering two task families (`kinematic_arm` planar redundant manipulator repertoire and `anisotropic_rastrigin` rotated multimodal landscapes). Every returned elite is re-verified by the black-box oracle, reporting `mse = 1 - normalized_qd_score`, archive coverage ratio, mean elite quality, CVaR-10% tail quality, and paired comparisons against `MAP-Elites`, `CMA-ME`, `sep-CMA-MAE`, and `LM-MA-MAE`.
