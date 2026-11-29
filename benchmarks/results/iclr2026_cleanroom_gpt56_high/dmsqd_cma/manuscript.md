# Realized-Step Rank-One Separable CMA-MAE for Bounded High-Dimensional Quality-Diversity Optimization

## Abstract
Quality-diversity optimization seeks a repertoire that is simultaneously high-performing and behaviorally diverse under a finite black-box evaluation budget. We present Realized-Step Rank-One Separable CMA-MAE, a single-emitter method for bounded, high-dimensional decision spaces. Candidates are ranked by improvement over per-cell annealing thresholds, while a diagonal Gaussian search distribution is adapted using evolution paths, cumulative step-size adaptation, and a diagonal rank-one covariance update. Adaptation uses the displacement actually realized after coordinatewise clipping rather than the unevaluated Gaussian proposal. Rank-$\mu$ covariance adaptation, mirror reflection, and stagnation-triggered restarts are disabled. Excluding black-box evaluation and the returned archive, the method has linear time and memory dependence on decision dimension. Across 16 validation tasks with $d\in\{24,36,48,64\}$ and 952 evaluations per task, it obtains normalized QD-score $0.585971$ and the primary loss $\mathrm{mse}=0.414029$, compared with $0.553826$ and $0.446174$ for separable CMA-MAE. On a held-out test split, it obtains QD-score $0.579163$ and $\mathrm{mse}=0.420837$. Ablations identify cumulative step-size adaptation and evolution paths as the largest contributors, with a smaller benefit from diagonal rank-one adaptation. The held-out mean advantage over separable CMA-MAE is positive but not conclusive under the reported paired 95% interval.

## Introduction
Quality-diversity (QD) optimization differs from conventional black-box optimization by seeking a collection of solutions rather than one maximizer. Let $x\in[l,u]^d$ be a bounded decision vector, $f(x)\in(0,1]$ its quality, and $b(x)\in[-1,1]^2$ its behavioral descriptor. A discretization map $e(b)$ assigns each descriptor to one of $g^2$ cells. If $q_e$ is the best quality stored in cell $e$, with an empty cell contributing zero, the normalized QD-score is

$$\operatorname{QD}(\mathcal A)=\frac{1}{g^2}\sum_{e=1}^{g^2}q_e.$$

The benchmark primary metric is

$$\mathrm{mse}=1-\operatorname{QD}(\mathcal A),$$

averaged across black-box QD tasks. Lower loss therefore requires an effective balance between archive coverage and elite quality.

Covariance-matrix adaptation is attractive for QD because it extracts search directions from ranked, derivative-free observations. A full covariance matrix, however, requires quadratic state and update costs in $d$. Separable CMA-MAE replaces it with coordinatewise variances, while per-cell annealing thresholds transform progress throughout the archive into a scalar ranking signal. Bounded domains create an additional discrepancy: a Gaussian proposal may lie outside the feasible box, so its sampled displacement can differ from the candidate actually evaluated after boundary handling. Learning from the sampled displacement then adapts the distribution toward a step that did not occur.

We address these constraints with a compact single-emitter method. Every proposal is clipped to the feasible box, and distribution adaptation uses its realized post-clipping displacement. Evolution paths accumulate directional evidence, cumulative step-size adaptation controls global scale, and a diagonal rank-one update adapts coordinatewise variance. Rank-$\mu$ adaptation is inactive. Restarts caused solely by five generations without archive improvement are also inactive, while numerical restarts at the step-size floor or excessive diagonal condition number remain enabled.

The contributions are fourfold. First, we give an implementation-faithful mathematical specification of bounded realized-step separable CMA-MAE, including its exact reverse-stable tie behavior. Second, we establish feasibility, archive monotonicity, threshold boundedness, evaluation-budget compliance, and bounded numerical-state invariants. Third, we show that its internal per-generation complexity is $O(Bd+B\log B)$ and its non-archive state is linear in $d$. Fourth, we report validation, held-out test, component-ablation, and step-size sensitivity results on bounded high-dimensional QD tasks.

## Related Work
MAP-Elites preserves the best solution discovered in each behavioral region. CVT-MAP-Elites replaces a regular grid whose size grows exponentially with descriptor dimension by a fixed number of Voronoi regions, thereby improving scalability in high-dimensional descriptor spaces (Vassiliades, Chatzilygeroudis, and Mouret, 2016, arXiv:1610.05729). MAP-Elites has also compared favorably with proximal policy optimization in deterministic locomotion experiments (Brych and Cully, 2020, arXiv:2009.08438). Multi-Task Multi-Behavior MAP-Elites transfers information among related tasks while retaining multiple behavioral repertoires (Anne and Mouret, 2023, arXiv:2305.01264).

CMA-ME combines covariance-matrix adaptation with behavioral archiving to illuminate continuous behavior spaces more efficiently (Fontaine, Togelius, Nikolaidis, and Hoover, 2019, arXiv:1912.02400). CMA-MAE introduced per-cell annealing thresholds to address premature abandonment of objective quality, flat objectives, and low-resolution archives (Fontaine and Nikolaidis, 2022, arXiv:2205.10752). Separable and limited-memory CMA-MAE variants reduce the quadratic dependence on decision dimension and enable optimization of high-dimensional controllers (Tjanaka, Fontaine, Lee, Kalkar, et al., 2022, arXiv:2210.02622). Our method belongs to this lineage but specializes the separable variant to bounded search, realized displacement adaptation, and a rank-one-only diagonal covariance update.

Decision dimension and descriptor dimension present different scaling problems. The present study uses high-dimensional decision vectors and two-dimensional descriptors. Discount Model Search instead targets high-dimensional descriptor spaces by learning a smooth representation of discount values that avoids collisions in a histogram of measures (Tjanaka, Chen, Fontaine, and Nikolaidis, 2026, arXiv:2601.01082). These methods address complementary axes of QD scalability.

Alternative high-dimensional black-box optimizers provide useful context. The implicit-natural-gradient framework of Lyu and Tsang (2019, arXiv:1910.04301) interprets optimization as stochastic distributional learning. Optimistic and higher-order gradient learning estimate first- and second-order local information from black-box observations and have been applied to high-dimensional nonlinear problems (Kfir, Sarafian, Kraus, and Louzoun, 2025, arXiv:2502.04829). A broad particle- and astrophysics-oriented comparison further shows that the best global optimizer depends strongly on the objective geometry and evaluation regime, with CMA-ES, differential evolution, particle swarm optimization, Bayesian optimization, and other methods exhibiting different strengths (DarkMachines High Dimensional Sampling Group et al., 2021, arXiv:2101.04525). Unlike these single-objective approaches, our selection signal is coupled to a persistent behavioral archive.

Explicit diversity maintenance is not the only possible route to exploration. Boldi and Spector (2023, arXiv:2305.07767) investigate whether multi-objective structure and dimensionality reduction can recover problem-solving benefits commonly attributed to QD without maintaining diversity explicitly. Our objective is different: the archive itself is part of the required output, so explicit cellwise elite preservation remains necessary.

QD evaluation is sensitive to task family, descriptor design, archive geometry, and stochasticity. Schneider, Pfisterer, Thomas, and Bischl (2022, arXiv:2204.14061) construct QD problems from machine-learning hyperparameter optimization. Flageat, Lim, Grillotti, Allard, et al. (2022, arXiv:2211.02193) define neuroevolution benchmarks and robustness-corrected QD metrics, while Chalumeau, Pierrot, Mace, Flajolet, et al. (2022, arXiv:2211.13742) emphasize hard-exploration control benchmarks. These works motivate restricting our empirical conclusions to the stated bounded suite.

Finally, Hi-End-MAE is a hierarchical encoder-driven masked autoencoder for medical image segmentation (Tang, Yao, Ma, Wu, et al., 2025, arXiv:2502.08347). Despite sharing the acronym MAE, it concerns masked autoencoding rather than MAP-Annealing and has no algorithmic relationship to CMA-MAE; the distinction prevents terminological ambiguity.

## Methodology
### Search state and initialization

Let $B$ be the batch size and

$$\mu=\max(1,\lfloor B/2\rfloor).$$

The optimizer maintains a mean $m\in\mathbb R^d$, diagonal covariance vector $c\in\mathbb R_{>0}^d$, global step size $\sigma$, covariance path $p_c$, step-size path $p_\sigma$, elite qualities $A_q$, elite solutions $A_x$, and per-cell annealing thresholds $\theta$. Initially, $A_q(e)=-\infty$, while $A_x$, $\theta$, $p_c$, and $p_\sigma$ are zero. The mean begins at the box midpoint, $m_j=(l+u)/2$, and $c=\mathbf 1$.

The initial step size is

$$\sigma_0=\operatorname{clip}\left(0.38\sqrt{\frac{32}{\max(d,16)}},10^{-3},2.5\right).$$

For ranks $i=1,\ldots,\mu$, positive logarithmic weights are

$$\widetilde w_i=\log(\mu+0.5)-\log i,\qquad w_i=\frac{\widetilde w_i}{\sum_{j=1}^{\mu}\widetilde w_j},\qquad \mu_{\mathrm{eff}}=\frac{1}{\sum_{i=1}^{\mu}w_i^2}.$$

The active adaptation constants are

$$c_c=\frac{4+\mu_{\mathrm{eff}}/d}{d+4+2\mu_{\mathrm{eff}}/d},\qquad c_\sigma=\frac{\mu_{\mathrm{eff}}+2}{d+\mu_{\mathrm{eff}}+5},$$

$$c_1=\frac{2}{(d+1.3)^2+\mu_{\mathrm{eff}}},$$

$$d_\sigma=1+2\max\left(0,\sqrt{\frac{\mu_{\mathrm{eff}}-1}{d+1}}-1\right)+c_\sigma,$$

and

$$\chi_d=\sqrt d\left(1-\frac{1}{4d}+\frac{1}{21d^2}\right).$$

The implementation computes a conventional rank-$\mu$ learning rate, but its active multiplier is zero. It therefore contributes neither covariance decay nor a covariance update.

### Candidate generation and archive annealing

At generation $t$, independently draw $z_i\sim\mathcal N(0,I_d)$ and form sampled steps

$$y_i=\sqrt{c^{(t)}}\odot z_i.$$

Mirror reflection is inactive. The evaluated candidates are coordinatewise clipped:

$$x_i=\operatorname{clip}\left(m^{(t)}+\sigma^{(t)}y_i,l,u\right).$$

Evaluation returns $q_i=f(x_i)$ and descriptor $b_i=b(x_i)$, from which the grid map produces cell $e_i$. Candidates are processed in batch order. Before updating the threshold for candidate $i$, its improvement is

$$\Delta_i=q_i-\theta_{e_i}.$$

If $q_i>A_q(e_i)$, the archive stores $(q_i,x_i)$. Independently, if $q_i>\theta_{e_i}$, the threshold learning rate $\alpha=0.05$ gives

$$\theta_{e_i}\leftarrow\theta_{e_i}+0.05(q_i-\theta_{e_i})=0.95\theta_{e_i}+0.05q_i.$$

Consequently, candidates assigned to the same cell within one batch can observe different thresholds.

Selection exactly follows

$$I_t=\operatorname{reverse}\bigl(\operatorname{stable\_argsort}_{\uparrow}(\Delta)\bigr)_{1:\mu}.$$

Thus candidates are ordered by descending improvement, but the order is not stable for ties: because an ascending stable permutation is reversed, equal-score candidates appear in decreasing batch-index order. The first $\mu$ indices are selected even if every improvement is nonpositive.

### Realized-step distribution adaptation

Adaptation uses the evaluated displacement

$$s_i=\frac{x_i-m^{(t)}}{\sigma^{(t)}},\qquad \bar s=\sum_{k=1}^{\mu}w_k s_{I_{t,k}}.$$

The mean and whitened step are

$$m^{(t+1)}=\operatorname{clip}\left(m^{(t)}+\sigma^{(t)}\bar s,l,u\right),\qquad v=\bar s\oslash\sqrt{c^{(t)}},$$

where $\odot$ and $\oslash$ denote coordinatewise multiplication and division.

The step-size path is

$$p_\sigma^{(t+1)}=(1-c_\sigma)p_\sigma^{(t)}+\sqrt{c_\sigma(2-c_\sigma)\mu_{\mathrm{eff}}}\,v.$$

Cumulative step-size adaptation then applies

$$\sigma^{(t+1)}=\exp\left(\operatorname{clip}\left[\log\sigma^{(t)}+\frac{c_\sigma}{d_\sigma}\left(\frac{\lVert p_\sigma^{(t+1)}\rVert_2}{\chi_d}-1\right),\log 10^{-3},\log 2.5\right]\right).$$

Let $r_t$ be the number of completed generations since the most recent restart before generation $t$ is counted. Define

$$a_t=\sqrt{\max\left(\operatorname{tiny},1-(1-c_\sigma)^{2(r_t+1)}\right)},$$

$$h_\sigma=\mathbf 1\left[\frac{\lVert p_\sigma^{(t+1)}\rVert_2}{a_t}<\left(1.4+\frac{2}{d+1}\right)\chi_d\right],$$

where $\operatorname{tiny}$ is the smallest positive normal floating-point value. The covariance path is

$$p_c^{(t+1)}=(1-c_c)p_c^{(t)}+h_\sigma\sqrt{c_c(2-c_c)\mu_{\mathrm{eff}}}\,\bar s.$$

Only the diagonal rank-one update is active:

$$c^{(t+1)}=\operatorname{clip}\left((1-c_1)c^{(t)}+c_1\left[(p_c^{(t+1)})^2+(1-h_\sigma)c_c(2-c_c)c^{(t)}\right],10^{-30},10^{30}\right),$$

with squares and clipping applied coordinatewise.

### Restarts

After adaptation, a restart occurs if

$$\sigma^{(t+1)}\leq10^{-3}(1+10^{-12})$$

or

$$\frac{\max_j c_j^{(t+1)}}{\min_j c_j^{(t+1)}}>10^6.$$

A restart caused only by five generations without archive improvement is disabled. On restart, $m$ is drawn uniformly from the complete box $[l,u]^d$, $\sigma$ is reset to $\sigma_0$, $c$ to $\mathbf 1$, and both paths to zero. The elite archive and annealing thresholds persist.

### Algorithm

```text
Input: quality/descriptor oracle, bounds [l,u]^d, grid size g,
       generation budget T, batch size B, random seed
Initialize A.quality = -infinity, A.solutions = 0, theta = 0
Set mu = max(1, floor(B/2)); compute weights and CMA constants
Set m = (l+u)/2, c = 1, p_c = p_sigma = 0, sigma = sigma_0
Set generations_since_restart = 0
for t = 1,...,T do
    old_m = m; old_c = c; old_sigma = sigma
    draw z_i ~ N(0,I_d), i = 1,...,B
    y_i = sqrt(old_c) * z_i
    x_i = clip(old_m + old_sigma * y_i, l, u)
    evaluate (q_i,b_i) and map each b_i to cell e_i
    for i = 1,...,B in increasing batch order do
        Delta_i = q_i - theta[e_i]
        if q_i > A.quality[e_i] then store (q_i,x_i) in A
        if q_i > theta[e_i] then
            theta[e_i] = theta[e_i] + 0.05 * (q_i - theta[e_i])
    order = reverse(stable_argsort_ascending(Delta))
    I = first mu entries of order
    s_i = (x_i - old_m) / old_sigma
    bar_s = sum_{k=1}^{mu} w_k * s_{I_k}
    m = clip(old_m + old_sigma * bar_s, l, u)
    update p_sigma and sigma by cumulative step-size adaptation
    compute h_sigma and update p_c
    update c using only the diagonal rank-one path term
    clip c coordinatewise to [1e-30,1e30]
    generations_since_restart += 1
    if sigma <= 1e-3*(1+1e-12) or max(c)/min(c) > 1e6 then
        draw m uniformly from [l,u]^d
        reset sigma = sigma_0, c = 1, p_c = p_sigma = 0
        generations_since_restart = 0
return A
```

### Theoretical properties

**Proposition 1 (feasibility).** Every evaluated candidate, updated mean, archived solution, and restart mean lies in $[l,u]^d$.

*Proof.* Candidate and mean updates apply coordinatewise clipping. Restart means are sampled from the box, and only evaluated candidates are archived.

**Proposition 2 (archive monotonicity).** For every cell $e$, $A_q^{(t+1)}(e)\geq A_q^{(t)}(e)$. With positive qualities and empty cells contributing zero, the normalized QD-score is nondecreasing as evaluations accumulate.

*Proof.* An occupied cell is replaced only when a candidate has strictly greater quality. All other archive entries remain unchanged.

**Proposition 3 (threshold boundedness).** If $q_i\in(0,1]$ and $\theta_e$ starts at zero, then $0\leq\theta_e\leq1$, and $\theta_e$ is nondecreasing.

*Proof.* An update occurs only when $q_i>\theta_e$ and replaces the threshold with the convex combination $0.95\theta_e+0.05q_i$, which lies between the old threshold and $q_i$.

**Proposition 4 (numerical-state bounds).** After every completed update or restart,

$$10^{-3}\leq\sigma\leq2.5,\qquad 10^{-30}\leq c_j\leq10^{30}.$$

*Proof.* The log step size and each diagonal covariance entry are explicitly clipped to these intervals. A restart replaces them by values within the same intervals. These are numerical invariants, not convergence guarantees.

**Proposition 5 (budget compliance).** With $T$ generations and batch size $B$, the algorithm performs exactly $TB$ candidate evaluations.

*Proof.* Each generation makes one oracle call on exactly $B$ candidates, and neither archive insertion nor restart invokes the oracle.

### Complexity

Excluding black-box evaluation and descriptor-to-cell mapping, sampling, boundary handling, archive processing, and adaptation require $O(Bd)$ time per generation; ranking requires $O(B\log B)$. If batched evaluation costs $C_{\mathrm{eval}}(B,d)$, total time is

$$O\left(T\left[C_{\mathrm{eval}}(B,d)+Bd+B\log B\right]\right).$$

Working memory is $O(Bd+d)$ for candidates, samples, paths, and diagonal distribution state. The required archive uses $O(g^2d)$ memory for solutions and $O(g^2)$ for qualities and thresholds. The complete memory requirement is therefore $O(Bd+g^2d+g^2)$, while the adaptive search distribution itself is $O(d)$ rather than the $O(d^2)$ state of full-covariance adaptation.

## Experiments
### Protocol

Evaluation used 16 validation tasks and 16 held-out test tasks. Decision dimensions were $d\in\{24,36,48,64\}$, bounds were $[-2.5,2.5]^d$, the descriptor archive was a $14\times14$ grid, and every run used 34 generations of 28 candidates. The budget was therefore exactly $34\times28=952$ evaluations per task. Returned archive solutions were independently re-evaluated. Metrics were averaged across tasks: $\mathrm{mse}=1-$normalized QD-score, normalized QD-score, coverage ratio, and mean quality among occupied cells. The validation split supported method selection and ablation; the test split was reserved for the final selected method.

### Validation results

| Method | MSE $\downarrow$ | QD-score $\uparrow$ | Coverage $\uparrow$ | Mean elite quality $\uparrow$ |
|---|---:|---:|---:|---:|
| MAP-Elites | 0.756524 | 0.243476 | 0.727000 | 0.350700 |
| CMA-ME | 0.486455 | 0.513545 | 0.789500 | 0.658200 |
| Separable CMA-MAE | 0.446174 | 0.553826 | 0.800100 | 0.697300 |
| Limited-memory MA-MAE | 0.501338 | 0.498662 | 0.793000 | 0.635000 |
| Realized-Step Rank-One Separable CMA-MAE | **0.414029** | **0.585971** | **0.802615** | **0.726253** |

The selected method lowers mean validation MSE by $0.032145$ relative to separable CMA-MAE. Expressed as paired baseline-MSE minus method-MSE differences with reported 95% $t$-interval half-widths, its advantages are $0.342495\pm0.078557$ over MAP-Elites, $0.072426\pm0.029101$ over CMA-ME, $0.032145\pm0.025319$ over separable CMA-MAE, and $0.087309\pm0.035623$ over limited-memory MA-MAE. Its recorded aggregate runtime was 57.1 ms, but hardware and baseline timing conditions were not recorded, so no comparative speed claim is made.

### Held-out test results

| Method | MSE $\downarrow$ | QD-score $\uparrow$ | Coverage $\uparrow$ | Mean elite quality $\uparrow$ |
|---|---:|---:|---:|---:|
| MAP-Elites | 0.762886 | 0.237114 | 0.729900 | 0.339800 |
| CMA-ME | 0.477518 | 0.522482 | 0.790200 | 0.669000 |
| Separable CMA-MAE | 0.439762 | 0.560238 | **0.804500** | 0.700500 |
| Limited-memory MA-MAE | 0.491360 | 0.508640 | 0.787900 | 0.650600 |
| Realized-Step Rank-One Separable CMA-MAE | **0.420837** | **0.579163** | 0.787628 | **0.732895** |

The proposed method retains the best average test MSE, QD-score, and mean elite quality, but its coverage is lower than those of CMA-ME and separable CMA-MAE. Its paired MSE advantages are $0.342049\pm0.083603$, $0.056681\pm0.032067$, $0.018925\pm0.034976$, and $0.070523\pm0.046657$ against the four baselines in table order. The interval against separable CMA-MAE crosses zero. The result therefore establishes a positive observed mean difference, not a conclusive across-task advantage at the reported 95% level. Test MSE is $0.006808$ higher than validation MSE.

### Component ablations

Each row below removes or changes one mechanism while retaining the other selected settings. Positive $\Delta$MSE denotes degradation relative to the final validation result.

| Variant | Validation MSE | $\Delta$MSE |
|---|---:|---:|
| Complete method | 0.414029 | 0.000000 |
| Without evolution paths | 0.444609 | +0.030580 |
| Without cumulative step-size adaptation | 0.455033 | +0.041004 |
| Without rank-one covariance adaptation | 0.420841 | +0.006812 |
| Adapt with sampled pre-boundary steps | 0.414623 | +0.000594 |
| Enable five-generation stagnation restarts | 0.414029 | +0.000000 |

Cumulative step-size adaptation and evolution paths are the largest retained contributors. Diagonal rank-one covariance adaptation gives a smaller improvement, and realized displacement gives a marginal deterministic gain over sampled displacement. Enabling the stagnation restart changes none of the recorded aggregate metrics, supporting its removal without attributing performance improvement to that removal.

Two matched comparisons evaluate discarded mechanisms. With reflective boundary handling held fixed, enabling rank-$\mu$ adaptation raises MSE from $0.414269$ to $0.418524$, a degradation of $0.004255$. With rank-$\mu$ inactive and other settings matched, clipping lowers MSE from $0.414269$ under reflection to $0.414029$, a gain of $0.000240$. These small comparisons support the selected configuration on this suite but do not establish that rank-one-only adaptation or clipping is universally preferable.

### Step-size sensitivity

Changing the initial scale coefficient from $0.38$ to $0.25$ or $0.55$ increases validation MSE to $0.432850$ and $0.430506$, respectively. Reducing the maximum step size from $2.5$ to $1.25$ leaves every aggregate metric unchanged at recorded precision. The runs therefore show sensitivity to initialization but no observed use of step sizes above $1.25$.

## Limitations
The evaluation covers 16 tasks per split, four decision dimensions, one two-dimensional descriptor geometry, one archive resolution, and one evaluation budget. It supports claims about bounded high-dimensional decision search, not high-dimensional descriptors, noisy objectives, alternative tessellations, or substantially longer runs.

Uncertainty is paired across tasks rather than estimated from repeated independent seeds. In particular, the held-out MSE advantage over separable CMA-MAE is smaller than its reported 95% interval half-width. Repeated seeds and larger task collections are required to characterize stochastic variance.

A diagonal covariance cannot represent rotated dependencies among decision variables. The term rank-one refers to the path statistic used to update diagonal entries; the method does not retain a full outer-product covariance. Full or limited-memory adaptation may be preferable when non-axis-aligned structure dominates.

Coordinatewise clipping guarantees feasibility but places probability mass on domain faces and distorts the Gaussian distribution near boundaries. Realized-step adaptation makes the update consistent with evaluated candidates but does not eliminate this boundary bias. Its observed advantage over reflection is only $0.000240$ validation MSE.

Threshold updates are sequential within each batch, so candidates sharing a cell can receive order-dependent improvements. Selection has an additional deterministic order dependence: reversing an ascending stable sort causes exact improvement ties to favor larger batch indices. Neither behavior is permutation-invariant. Threshold initialization at zero also assumes positive bounded qualities; negative or unbounded objectives require another initialization or normalization.

The single emitter may concentrate on a restricted part of behavior space. This is consistent with its held-out coverage being lower than separable CMA-MAE despite higher QD-score and elite quality. Multi-emitter scheduling or explicit coverage pressure could improve robustness but is outside the evaluated method.

Restarts occur only at the step-size floor or when the diagonal condition ratio exceeds $10^6$. Disabling stagnation restarts was harmless at the tested budget but may permit prolonged stagnation in longer runs. Finally, the stated propositions are invariants of the implementation. They do not guarantee global convergence, optimal coverage, or finite-sample superiority.

## References
- Discount Model Search for Quality Diversity Optimization in High-Dimensional Measure Spaces. DOI: 10.48550/arXiv.2601.01082
- Multi-Task Multi-Behavior MAP-Elites. DOI: 10.48550/arXiv.2305.01264
- Training Diverse High-Dimensional Controllers by Scaling Covariance Matrix Adaptation MAP-Annealing. DOI: 10.48550/arXiv.2210.02622
- Covariance Matrix Adaptation MAP-Annealing. DOI: 10.48550/arXiv.2205.10752
- Competitiveness of MAP-Elites against Proximal Policy Optimization on locomotion tasks in deterministic simulations. DOI: 10.48550/arXiv.2009.08438
- Covariance Matrix Adaptation for the Rapid Illumination of Behavior Space. DOI: 10.48550/arXiv.1912.02400
- Using Centroidal Voronoi Tessellations to Scale Up the Multi-dimensional Archive of Phenotypic Elites Algorithm. DOI: 10.48550/arXiv.1610.05729
- Black-box Optimizer with Implicit Natural Gradient. DOI: 10.48550/arXiv.1910.04301
- Optimistic Gradient Learning with Hessian Corrections for High-Dimensional Black-Box Optimization. DOI: 10.48550/arXiv.2502.04829
- A comparison of optimisation algorithms for high-dimensional particle and astrophysics applications. DOI: 10.48550/arXiv.2101.04525
- A Collection of Quality Diversity Optimization Problems Derived from Hyperparameter Optimization of Machine Learning Models. DOI: 10.48550/arXiv.2204.14061
- Hi-End-MAE: Hierarchical encoder-driven masked autoencoders are stronger vision learners for medical image segmentation. DOI: 10.48550/arXiv.2502.08347
- Can the Problem-Solving Benefits of Quality Diversity Be Obtained Without Explicit Diversity Maintenance?. DOI: 10.48550/arXiv.2305.07767
- Benchmarking Quality-Diversity Algorithms on Neuroevolution for Reinforcement Learning. DOI: 10.48550/arXiv.2211.02193
- Assessing Quality-Diversity Neuro-Evolution Algorithms Performance in Hard Exploration Problems. DOI: 10.48550/arXiv.2211.13742

## Appendix A: Complete Experimental Trajectory Manifest

| Experiment | mse |
|---|---|
| baseline_source | 0.446173538 |
| baseline_subset | 0.458607799 |
| baseline_full | 0.446173538 |
| initial_subset | 0.457340223 |
| initial_full | 0.469521367 |
| seed0_subset | 0.944733696 |
| evolved0_subset | 0.459891755 |
| seed1_subset | 0.947790184 |
| evolved1_subset | 0.450922820 |
| evolved1_full | 0.420346947 |
| seed2_subset | 0.459452533 |
| evolved2_subset | 0.450855348 |
| evolved2_full | 0.418523838 |
| ablation0 | 0.434638663 |
| ablation1 | 0.454616209 |
| ablation2 | 0.417489893 |
| ablation3 | 0.414269344 |
| ablation4 | 0.420346947 |
| pruned | 0.414269344 |
| pruned_ablation0 | 0.444310642 |
| pruned_ablation1 | 0.454520717 |
| pruned_ablation2 | 0.421617648 |
| pruned_ablation3 | 0.414029014 |
| pruned_ablation4 | 0.415120865 |
| pruned_r1 | 0.414029014 |
| pruned_r1_ablation0 | 0.444609283 |
| pruned_r1_ablation1 | 0.455033279 |
| pruned_r1_ablation2 | 0.420840656 |
| pruned_r1_ablation3 | 0.414623412 |
| pruned_r1_ablation4 | 0.414029014 |
| pruned_r2 | 0.414029014 |
| rebuttal0 | 0.433860510 |
| sens_0_0 | 0.432850393 |
| sens_0_1 | 0.430505763 |
| sens_0_2 | 0.414029014 |
| final_test | 0.420836831 |
