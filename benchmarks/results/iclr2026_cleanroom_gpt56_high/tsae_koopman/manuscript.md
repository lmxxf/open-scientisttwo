# Bias-Centered Tolerance-Safeguarded Temporal Sparse Coding for Sequential Representations

## Abstract
Sparse autoencoders decompose overcomplete neural representations into latent directions, but position-wise encoding ignores sequential continuity and can force persistent offsets into nonnegative activations. We present a bias-centered temporal sparse-coding estimator that jointly learns a decoder bias, a unit-ball-constrained dictionary, and nonnegative sparse trajectories with quadratic temporal regularization. The selected method uses squared reconstruction loss, a zero-initialized trainable bias, unaccelerated proximal gradient initialized by a spectral Lipschitz bound, finite backtracking, matched training and evaluation stopping criteria, mean-residual bias updates, and projected block-coordinate dictionary updates with line search. On held-out sequential representations, it obtains a validation composite loss of 0.331400, compared with 0.518590 for a Laplacian temporal sparse autoencoder. On an independent test split, the corresponding losses are 0.338329 and 0.531886. The improvement is dominated by reconstruction: validation normalized clean MSE decreases from 0.653251 to 0.157180, while support F1 decreases from 0.3919 to 0.2940 and the mean active count increases from 16.55 to 40.21. Ablations identify small benefits from the learned bias and code backtracking and a larger benefit from dictionary adaptation in a matched comparison. The implemented safeguards admit scale-dependent numerical increases, so they neither produce a mathematically nonincreasing objective sequence nor prove convergence of infinitely many alternating passes. The evidence supports improved fidelity and composite performance, but not improved sparse-support identification or semantic interpretability.

## Introduction
Sparse autoencoders represent an activation vector as a sparse combination of directions from an overcomplete dictionary. Such decompositions are useful in mechanistic interpretability because they may separate features superposed in the original representation. Standard sparse autoencoders commonly encode positions independently even when their inputs form ordered sequences. This discards the prior that semantic state often persists across adjacent positions and that abrupt latent transitions may be less common than local observation noise.

Let the training set contain sequences $X^{(s)}\in\mathbb{R}^{T_s\times d}$ for $s=1,\ldots,S$. We seek nonnegative trajectories $Z^{(s)}\in\mathbb{R}_+^{T_s\times m}$ over an overcomplete dictionary $D\in\mathbb{R}^{d\times m}$, where $m>d$. A useful representation must balance reconstruction fidelity, latent-support recovery, and preservation of information useful to downstream prediction. These criteria need not agree: weak sparsity can improve reconstruction by activating more atoms, whereas stronger sparsity may improve precision while suppressing genuine features. Temporal regularization adds a further trade-off because excessive smoothing can erase real transitions.

Nonnegative coding also makes additive offsets consequential. Without an explicit decoder bias, a persistent signed component must be synthesized from positive latent activations and dictionary atoms. This can consume support capacity and entangle background location with learned features. We therefore augment temporal sparse coding with a trainable additive bias and alternate among code inference, bias estimation, and constrained dictionary adaptation.

The resulting estimator combines nonnegative $\ell_1$ coding, a quadratic first-difference penalty, a learned decoder bias, and projected block-coordinate dictionary updates. Coding uses deterministic, unaccelerated proximal gradient. A spectral bound initializes the step, finite backtracking tests a quadratic majorizer, and a second finite search responds to code-objective increases. At the alternating-pass level, the complete preceding state is restored only when the joint objective increase exceeds $10^{-10}\max\{1,|F|\}$; smaller increases are retained. Training and evaluation use identical iteration limits and stopping tolerances.

The contributions are fourfold. First, we formulate a bias-centered temporal sparse-coding objective whose equations and hyperparameters match the executed estimator. Second, we specify the finite backtracking, tolerance allowances, and exhaustion behavior exactly. Third, we distinguish convex fixed-dictionary properties from the weaker guarantees of the finite, jointly nonconvex alternating procedure. Fourth, we evaluate reconstruction, support recovery, linear-probe accuracy, component ablations, numerical sensitivity, and computational cost under a held-out composite metric.

## Related Work
### Sparse autoencoders for interpretability

Cunningham et al. (2023) use sparse autoencoders to resolve polysemantic language-model activations into sparse, potentially monosemantic directions. Subsequent work has concentrated on the reconstruction-sparsity frontier. Gated sparse autoencoders separate support selection from magnitude estimation to reduce shrinkage induced by an $\ell_1$ penalty (Rajamanoharan et al., 2024a). Top-$k$ autoencoders directly control the number of active features and exhibit systematic scaling behavior (Gao et al., 2024). JumpReLU autoencoders optimize discontinuous thresholds and an $\ell_0$ objective through straight-through estimators (Rajamanoharan et al., 2024b). Gemma Scope demonstrates the feasibility of training and releasing large collections of sparse autoencoders across model layers and scales (Lieberum et al., 2024). These approaches modify sparsity mechanisms or deployment scale; the present method retains nonnegative $\ell_1$ coding and changes the treatment of sequential dependence and additive location.

Hierarchical sparse autoencoders explicitly model relations among learned concepts and can improve reconstruction and semantic organization (Muchane et al., 2025). That structure acts across features, whereas the quadratic prior studied here acts across neighboring positions of each latent trajectory. The two priors are conceptually complementary.

### Temporal representation learning

Bhalla et al. (2025) argue that token-independent sparse autoencoders overemphasize local concepts and introduce a contrastive temporal objective encouraging adjacent-token consistency. We share the premise that sequential structure is informative but use a quadratic first-difference penalty. This choice gives a convex fixed-dictionary coding problem with an explicit Lipschitz bound, at the cost of representing only uniform local smoothness rather than contrastive semantic persistence.

Temporal dependence has also been modeled through learned attention. Wu et al. (2020) use contextualized temporal attention in sequential recommendation, allowing the influence of historical events to depend on time and context. Our estimator instead assumes uniform local coupling and uses neither attention nor context-dependent kernels. Holme and Saramäki (2021) emphasize more generally that discarding temporal organization can alter dynamics and prediction. In video representation learning, DropMAE suppresses spatial shortcuts during masked reconstruction to strengthen temporal correspondence (Wu et al., 2023). Although its architecture differs from sparse dictionary learning, it likewise illustrates that reconstruction objectives may neglect temporal relations unless those relations are exposed explicitly.

### Dictionary learning and predictive sparse coding

Classical dictionary-learning theory clarifies both the value and difficulty of sparse recovery. Gribonval et al. (2014) analyze local minima for overcomplete dictionary learning under noise and outliers. Rambhatla et al. (2019) prove coefficient and dictionary recovery for an alternating online method under suitable initialization and generative assumptions. Those guarantees do not transfer to the finite-pass, temporally coupled estimator studied here, but they motivate explicit dictionary constraints and a separation between coding guarantees and joint recovery claims.

Ghanem and Ahuja (2011) combine sparse representation and classification in a probabilistic discriminative dictionary-learning framework. Our dictionary is trained without a classification term; classification appears only in post hoc linear-probe evaluation. Mehta and Gray (2012) relate predictive sparse-coding generalization to encoder stability, including in overcomplete settings. Their analysis motivates stable inference and downstream evaluation but does not provide a generalization bound for the present temporally coupled, data-adapted dictionary.

## Methodology
### Objective

For sequence $s$, reconstruction is

$$\widehat{X}^{(s)}=\mathbf{1}_{T_s}b^\top+Z^{(s)}D^\top,$$

where $b\in\mathbb{R}^d$ is a shared decoder bias, $D=[d_1,\ldots,d_m]\in\mathbb{R}^{d\times m}$, and $Z^{(s)}\geq0$. Let $B_s\in\mathbb{R}^{(T_s-1)\times T_s}$ be the first-difference operator, so $(B_sZ)_t=Z_{t+1}-Z_t$. The selected estimator minimizes

$$F(D,b,\{Z^{(s)}\})=\sum_{s=1}^S\left[\frac{1}{2}\left\|X^{(s)}-\mathbf{1}_{T_s}b^\top-Z^{(s)}D^\top\right\|_F^2+\lambda\sum_{t,k}Z_{tk}^{(s)}+\frac{\gamma}{2}\left\|B_sZ^{(s)}\right\|_F^2\right]$$

subject to

$$Z^{(s)}\geq0,\qquad \|d_k\|_2\leq1\quad(k=1,\ldots,m).$$

Because the codes are nonnegative, $\sum_{t,k}Z_{tk}^{(s)}=\|Z^{(s)}\|_1$. The effective hyperparameters are $\lambda=0.12$, $\gamma=0.12$, four alternating passes, at most 300 code iterations, relative-objective tolerance $10^{-6}$, and KKT tolerance $10^{-5}$. Computation is deterministic and uses 64-bit floating point. The decoder bias is active and initialized at zero. Explicit input centering, median bias initialization, pseudo-Huber loss, MAD calibration, and FISTA acceleration are disabled. Thus, despite the availability of robust-loss machinery, the executed estimator uses ordinary squared loss.

### Nonnegative temporal coding

For fixed $D$ and $b$, define $X_c=X-\mathbf{1}b^\top$ and

$$h(Z)=\frac{1}{2}\|X_c-ZD^\top\|_F^2+\frac{\gamma}{2}\|BZ\|_F^2.$$

Its gradient is

$$\nabla h(Z)=(ZD^\top-X_c)D+\gamma B^\top BZ.$$

Since $\|B^\top B\|_2\leq4$, a valid Lipschitz bound is

$$L=\|D\|_2^2+4\gamma.$$

The initial step is $\eta=1/L$. At search point $Y$, the proximal proposal is

$$Z^+=\left[Y-\eta\left(\nabla h(Y)+\lambda\mathbf{1}\right)\right]_+.$$

The selected solver is unaccelerated, so $Y=Z$ after each completed iteration. Backtracking performs at most 32 checked trials. A checked trial is accepted when

$$h(Z^+)\leq h(Y)+\langle\nabla h(Y),Z^+-Y\rangle+\frac{\|Z^+-Y\|_F^2}{2\eta}+10^{-11}\max\{1,|h(Y)|\}.$$

A failed trial halves $\eta$. If all 32 checks fail, the step is halved after the final failure and one additional candidate is constructed without evaluating the majorization inequality for that candidate. Therefore not every candidate emitted by this finite block is certified by the majorizer test.

The complete code objective $F_Z(Z)=h(Z)+\lambda\sum_{t,k}Z_{tk}$ is then evaluated. If

$$F_Z(Z^+)>F_Z(Z)+10^{-12}\max\{1,|F_Z(Z)|\},$$

the search point is reset to the current code, momentum is reset, and a second search starts with a step no larger than $1/L$. This search evaluates at most 40 successive halvings and stops at the first candidate satisfying the tolerance-relaxed objective test. If all 40 trials fail, the last evaluated candidate is retained without restoration. After an iteration, the next trial step is $1.25\eta$, capped at $10^{12}$.

For $G=\nabla h(Z)+\lambda\mathbf{1}$, the implemented KKT residual is

$$r_{\mathrm{KKT}}=\max_{t,k}\begin{cases}|G_{tk}|,&Z_{tk}>10^{-10},\\ \max\{-G_{tk},0\},&Z_{tk}\leq10^{-10}.\end{cases}$$

Iteration stops only when both

$$\frac{|F_Z^{(i-1)}-F_Z^{(i)}|}{\max\{1,|F_Z^{(i-1)}|\}}\leq10^{-6}$$

and $r_{\mathrm{KKT}}\leq10^{-5}$, or when 300 iterations have been executed. Training and evaluation use the same limits and tolerances. Training codes are warm-started between alternating passes; evaluation codes start from zero.

### Bias and dictionary updates

After encoding all training sequences, the squared-loss bias proposal is the exact residual mean

$$b_j^+=\frac{1}{n}\sum_{s=1}^S\sum_{t=1}^{T_s}\left(X_{tj}^{(s)}-(Z^{(s)}D^\top)_{tj}\right),\qquad n=\sum_sT_s.$$

It is retained when its total reconstruction loss $E$ satisfies

$$E(b^+)\leq E(b)+10^{-12}\max\{1,|E(b)|\};$$

otherwise the old bias is restored. No robust-location Newton step is executed because robust loss is disabled.

Dictionary atoms are updated sequentially. With

$$R^{(s)}=X^{(s)}-\mathbf{1}b^\top-Z^{(s)}D^\top$$

and code column $z_k^{(s)}$, the squared-loss gradient and scalar diagonal curvature are

$$g_k=-\sum_s(R^{(s)})^\top z_k^{(s)},\qquad c_k=\sum_s\|z_k^{(s)}\|_2^2.$$

Inactive atoms are unchanged. Otherwise,

$$p_k=-\frac{g_k}{\max\{c_k,10^{-8}\}}.$$

Starting with $\alpha=0.30$, the proposal is

$$d_k^+=\Pi_{\|\cdot\|_2\leq1}(d_k+\alpha p_k).$$

Line search uses at most 24 trials and multiplies $\alpha$ by $0.5$ after rejection. A trial is retained when

$$E(d_k^+)\leq E(d_k)+10^{-12}\max\{1,|E(d_k)|\}.$$

If all 24 trials fail, the old atom is restored. The initial dictionary is also projected columnwise onto the unit Euclidean ball.

Before each alternating pass, the dictionary, bias, codes, and full objective are saved. If the completed pass satisfies

$$F_{p+1}>F_p+10^{-10}\max\{1,|F_p|\},$$

the complete saved state is restored. A pass whose objective increases by no more than this allowance is retained.

### Algorithm

```text
Input: training sequences {X^(s)}, evaluation sequences {X_eval^(q)}, initial D
Parameters: lambda=0.12, gamma=0.12, passes=4, code cap=300,
            relative tolerance=1e-6, KKT tolerance=1e-5

Project every column of D onto the unit Euclidean ball
Set b = 0 and every training code Z^(s) = 0

for pass = 1,...,4:
    Save D, b, all Z^(s), and full objective F_old

    for each training sequence X^(s):
        Z^(s) = TEMPORAL-PG(X^(s) - b, D, warm start Z^(s))

    Form residual targets X^(s) - Z^(s) D^T
    Propose b as their framewise mean
    Retain b if reconstruction loss is at most
        E_old + 1e-12 max(1, |E_old|); otherwise restore it

    for atom k = 1,...,m:
        Recompute residuals using the current dictionary
        If atom k is inactive, continue
        Form g_k and c_k; set p_k = -g_k / max(c_k, 1e-8)
        Set alpha = 0.30
        for at most 24 trials:
            Project d_k + alpha p_k onto the unit ball
            Retain the trial if reconstruction loss is at most
                E_old + 1e-12 max(1, |E_old|)
            Otherwise restore d_k and set alpha = 0.5 alpha
        If no trial is retained, restore d_k

    Evaluate F_new
    If F_new > F_old + 1e-10 max(1, |F_old|):
        Restore D, b, and all training codes

for each evaluation sequence X_eval^(q):
    Z_eval^(q) = TEMPORAL-PG(X_eval^(q) - b, D, zero initialization)
    X_hat^(q) = b + Z_eval^(q) D^T
return D, {Z_eval^(q)}, {X_hat^(q)}

TEMPORAL-PG(X_c, D, Z):
    L = ||D||_2^2 + 4 gamma; eta = 1 / L
    repeat at most 300 times:
        Compute grad = (Z D^T - X_c) D + gamma B^T B Z
        Try at most 32 majorizer checks, halving eta after each failure
        If all checks fail, construct one further candidate at the halved step
            without another majorizer check
        Evaluate the complete candidate objective
        If its increase exceeds 1e-12 max(1, |F_Z|):
            restart from Z and try at most 40 objective-checked halvings,
            beginning at min(eta_previous, 1/L)
        If all 40 trials fail, retain the last evaluated candidate
        Replace Z by the candidate
        Compute relative objective change and the KKT residual
        Stop if both tolerances hold
        Set the next trial step to min(1e12, 1.25 eta)
    return Z
```

### Theoretical properties

**Proposition 1 (convex coding subproblem).** For fixed $D$ and $b$, the objective in each $Z^{(s)}$ is convex because it is the sum of positive-semidefinite quadratics, a linear $\ell_1$ term on the nonnegative orthant, and the indicator of that orthant. It is not generally strictly convex. When $m>d$, $D$ has a nontrivial null space, and a temporally constant perturbation in that null space is also annihilated by the first-difference penalty. Uniqueness therefore requires additional, solution-dependent conditions.

**Proposition 2 (conditional proximal-gradient convergence).** The smooth coding gradient is Lipschitz with constant at most $L=\|D\|_2^2+4\gamma$. Exact proximal-gradient iterations with steps no larger than $1/L$ are descent iterations and, for the fixed-$D$, fixed-$b$ convex problem, have the standard $O(1/i)$ objective-gap rate. The implementation starts at $1/L$, and proposals that pass the stated majorizer condition satisfy its tolerance-relaxed descent test. However, the finite 32-trial block can emit an unchecked proposal, and the finite 40-trial objective search has no failure restoration. Consequently, the standard convergence theorem applies conditionally to iterations satisfying the acceptance conditions; it is not an unconditional theorem for every execution path. The 300-iteration cap further means that returned codes are tolerance-controlled approximations rather than exact minimizers.

**Proposition 3 (finite-pass tolerance control, not monotonic convergence).** For fixed codes and dictionary, the residual mean is the exact unconstrained minimizer of squared reconstruction loss with respect to $b$. Nevertheless, the implementation accepts both bias and dictionary proposals with increases as large as $10^{-12}\max\{1,|E|\}$. Likewise, the pass-level safeguard guarantees only

$$F_{p+1}\leq F_p+10^{-10}\max\{1,|F_p|\}$$

for a retained state; otherwise it restores $F_p$. This bound does not make $\{F_p\}$ nonincreasing. Because the permitted positive increments are not summably controlled, boundedness below does not imply convergence if passes continue indefinitely. The safeguard therefore supplies finite-pass drift control, not convergence of objective values, convergence of iterates, stationarity, dictionary recovery, or global optimality.

The unit-ball constraint prevents the scale degeneracy $D\mapsto aD$, $Z\mapsto Z/a$, which could otherwise reduce the $\ell_1$ term by increasing atom norms.

### Complexity

Let $n=\sum_sT_s$, $T_{\max}=\max_sT_s$, $P=4$, $I\leq300$, and $B_d\leq24$. One code-gradient or objective evaluation costs $O(Tdm+Tm)$, dominated by dense products involving $D$. Counting the majorizer trials, restart evaluations, and final gradient, one selected-solver iteration performs at most 76 smooth-objective or gradient evaluations. Thus a conservative training-code bound is $O(76PIndm)$, customarily simplified to $O(PIndm)$ when the fixed trial caps are treated as constants.

The sequential dictionary implementation recomputes residuals and complete data objectives for each atom and trial. Its conservative cost is $O(PB_dndm^2)$. Each encoding call also computes the dense spectral norm of $D$, costing $O(dm\min\{d,m\})$. For an evaluation sequence of length $T$, inference costs $O(76ITdm+dm\min\{d,m\})$.

Persistent training data, current codes, and the dictionary require $O(nd+nm+dm)$ memory. Pass rollback copies all training codes and therefore requires $\Theta(nm)$ working memory. Bias estimation materializes residuals for all training sequences and their concatenation, requiring $\Theta(nd)$ additional memory. Peak storage is consequently $O(n(d+m)+dm)$, apart from lower-order single-sequence temporaries.

## Experiments
### Evaluation protocol

Evaluation uses held-out sequential representations with input dimension $d=48$, an overcomplete dictionary of $m=192$ atoms, and 20 sequences in each full split. Component decisions use the validation split; the selected estimator is additionally evaluated on a separate test split.

The primary loss is

$$\mathrm{mse}=0.45\,\mathrm{normalized\_clean\_mse}+0.35(1-\mathrm{F1})+0.20(1-\mathrm{probe\_accuracy}),$$

where lower is better. Additional measurements include clean reconstruction MSE, fraction of variance explained (FVE), support precision and recall, mean active latent count, dictionary cosine recovery, and runtime. Paired differences compare per-sequence primary losses; the reported uncertainty values are 95% paired $t$ half-widths supplied by the evaluator.

### Validation results

| Method | Primary loss | Normalized clean MSE | F1 | Probe accuracy | FVE |
|---|---:|---:|---:|---:|---:|
| ReLU-ISTA SAE | 0.531302 | 0.679825 | 0.3907 | 0.9393 | 0.3202 |
| Top-$k$ SAE | 0.524160 | 0.669790 | 0.3993 | 0.9375 | 0.3302 |
| Gated SAE | 0.525643 | 0.675124 | 0.4029 | 0.9357 | 0.3249 |
| Laplacian temporal SAE | 0.518590 | 0.653251 | 0.391882 | 0.941071 | 0.346749 |
| Bias-centered temporal coding | **0.331400** | **0.157180** | 0.294006 | 0.932143 | **0.842820** |

Relative to the Laplacian temporal baseline, the selected method reduces primary loss by 0.187190, or 36.1%; the paired difference is $0.187190\pm0.008908$. Normalized clean MSE falls by 75.9%, and clean reconstruction MSE is 0.015010 rather than 0.062476. The gain is not uniform across criteria: support precision falls from 0.3852 to 0.1909, support F1 falls from 0.3919 to 0.2940, and probe accuracy falls from 0.9411 to 0.9321. Recall rises from 0.3994 to 0.6403, while the mean active count rises from 16.55 to 40.21. Thus the composite improvement is principally a high-fidelity, high-recall result obtained with substantially denser codes.

The recorded validation runtime is 6889 ms for the selected method and 101 ms for the Laplacian baseline. This difference is consistent with 300-iteration inference, repeated spectral-norm calculations, finite backtracking, and atomwise dictionary adaptation.

### Independent test results

| Method | Primary loss | Normalized clean MSE | F1 | Probe accuracy | FVE |
|---|---:|---:|---:|---:|---:|
| ReLU-ISTA SAE | 0.547122 | 0.681133 | 0.3574 | 0.9214 | 0.3189 |
| Top-$k$ SAE | 0.538963 | 0.670447 | 0.3701 | 0.9161 | 0.3296 |
| Gated SAE | 0.543418 | 0.676331 | 0.3669 | 0.9125 | 0.3237 |
| Laplacian temporal SAE | 0.531886 | 0.655062 | 0.3634 | 0.9286 | 0.3449 |
| Bias-centered temporal coding | **0.338329** | **0.160262** | 0.275109 | **0.9375** | **0.839738** |

On the test split, the selected method improves on the Laplacian baseline by $0.193556\pm0.009071$ in primary loss. Clean reconstruction MSE is 0.015129, normalized clean MSE is 0.160262, and the mean active count is 39.74. The reconstruction advantage persists, but support F1 remains lower than every reported baseline. Probe accuracy is higher than the test baselines, in contrast to its small validation deficit.

### Component ablations

| Configuration | Validation loss | Change from selected |
|---|---:|---:|
| Selected method | 0.331400 | 0.000000 |
| Decoder bias disabled | 0.333209 | +0.001809 |
| Code backtracking disabled | 0.331765 | +0.000365 |
| Code and pass-level tolerance safeguards disabled | 0.331400 | 0.000000 |
| Dictionary line search disabled | 0.331400 | 0.000000 |

The trainable decoder bias provides a small measurable improvement, and code backtracking provides a smaller one. Disabling the code and pass-level objective safeguards or disabling dictionary line search leaves the recorded metrics unchanged. These mechanisms constrain numerical behavior but have no demonstrated predictive benefit on this benchmark. Disabling explicit input centering also leaves the score unchanged; with zero bias initialization and median initialization disabled, that setting is operationally inert and is disabled in the selected estimator.

In a separate matched comparison using the immediately preceding bias-centered estimator, disabling dictionary adaptation increases validation loss from 0.332647 to 0.365497, a degradation of 0.032849. This supports retaining dictionary learning, although the comparison is not a one-at-a-time ablation of every other final setting.

### Numerical sensitivity

Increasing the code-iteration cap from 300 to 600 changes validation loss from 0.331400276 to 0.331397546. Tightening the relative-objective tolerance from $10^{-6}$ to $10^{-7}$ yields 0.331400276, and tightening the KKT tolerance from $10^{-5}$ to $10^{-6}$ yields 0.331400242. These differences are below $3\times10^{-6}$, indicating that the reported score is empirically insensitive to these stricter termination settings on this evaluation. This empirical stability does not repair the missing infinite-pass convergence guarantee.

## Limitations
The primary metric combines reconstruction, support recovery, and linear-probe accuracy using fixed weights. The selected method wins mainly through reconstruction while producing denser codes and lower support F1. It should therefore not be described as uniformly superior in sparsity, feature recovery, or interpretability. Support correspondence is also sensitive to non-identifiability, duplicated atoms, sign conventions, and permutations. Mean maximum dictionary cosine similarity does not establish semantic interpretability.

The alternating problem is jointly nonconvex. Convexity and standard proximal-gradient convergence theory apply only to coding with fixed dictionary and bias and, for the executed finite solver, only along iterations satisfying the relevant acceptance conditions. Four alternating passes do not guarantee a stationary point, dictionary recovery, or global optimality. The finite backtracking exhaustion paths prevent an unconditional claim that every code proposal satisfies the majorization condition or decreases the code objective.

The tolerance-based safeguards permit positive objective changes. An accepted dictionary trial may increase reconstruction loss by up to $10^{-12}\max\{1,|E|\}$, and a retained alternating pass may increase the full objective by up to $10^{-10}\max\{1,|F|\}$. Because these allowances are neither zero nor summably controlled, retained objectives are not provably nonincreasing, and boundedness below does not prove convergence under indefinitely many passes.

The learned bias is global across sequences and may absorb persistent signal rather than nuisance location. It may also become inappropriate under distribution shift. The quadratic temporal penalty assumes uniform local smoothness and can blur genuine discontinuities. No selected-method ablation removes temporal regularization entirely, and no direct temporal-coherence metric is reported; the observed gain therefore cannot be attributed exclusively to temporal smoothing.

The paired intervals treat sequences as the uncertainty source. They do not measure variability across initial dictionaries, training samples, or repeated model selection, and their interpretation depends on independence and distributional assumptions not verified here. The independent test split reduces direct test-set selection risk but does not eliminate adaptive validation overfitting.

Computational cost is substantial. Spectral norms are recomputed for every encoding call, atomwise dictionary updates repeatedly form dense residuals, rollback duplicates all training codes, and bias estimation simultaneously materializes and concatenates training residuals. These choices limit scalability to long sequences or substantially larger dictionaries.

## References
- Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability. DOI: 10.48550/arXiv.2511.05541
- Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2. DOI: 10.48550/arXiv.2408.05147
- Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. DOI: 10.48550/arXiv.2407.14435
- Scaling and evaluating sparse autoencoders. DOI: 10.48550/arXiv.2406.04093
- Improving Dictionary Learning with Gated Sparse Autoencoders. DOI: 10.48550/arXiv.2404.16014
- Sparse Autoencoders Find Highly Interpretable Features in Language Models. DOI: 10.48550/arXiv.2309.08600
- Déjà vu: A Contextualized Temporal Attention Mechanism for Sequential Recommendation. DOI: 10.48550/arXiv.2002.00741
- Incorporating Hierarchical Semantics in Sparse Autoencoder Architectures. DOI: 10.48550/arXiv.2506.01197
- A map of approaches to temporal networks. DOI: 10.48550/arXiv.2103.13615
- Comparison between illumination model and hydrodynamic simulation for a Direct Drive laser irradiated target. DOI: 10.48550/arXiv.1406.7762
- DropMAE: Learning Representations via Masked Autoencoders with Spatial-Attention Dropout for Temporal Matching Tasks. DOI: 10.48550/arXiv.2304.00571
- A Probabilistic Framework for Discriminative Dictionary Learning. DOI: 10.48550/arXiv.1109.2389
- Sparse and spurious: dictionary learning with noise and outliers. DOI: 10.48550/arXiv.1407.5155
- NOODL: Provable Online Dictionary Learning and Sparse Coding. DOI: 10.48550/arXiv.1902.11261
- On the Sample Complexity of Predictive Sparse Coding. DOI: 10.48550/arXiv.1202.4050

## Appendix A: Complete Experimental Trajectory Manifest

| Experiment | mse |
|---|---|
| baseline_source | 0.518590025 |
| baseline_subset | 0.510840839 |
| baseline_full | 0.518590025 |
| initial_subset | 0.515322790 |
| seed0_subset | 0.577490637 |
| evolved0_subset | 0.541468102 |
| seed1_subset | 0.554175595 |
| evolved1_subset | 0.490114604 |
| evolved1_full | 0.489312913 |
| seed2_subset | 0.389545514 |
| seed2_full | 0.347050122 |
| evolved2_subset | 0.383183577 |
| evolved2_full | 0.334049391 |
| ablation0 | 0.335556156 |
| ablation1 | 0.332647656 |
| ablation2 | 0.332146411 |
| ablation3 | 0.334049177 |
| ablation4 | 0.334053764 |
| pruned | 0.332647388 |
| pruned_ablation0 | 0.332796382 |
| pruned_ablation1 | 0.331400276 |
| pruned_ablation2 | 0.332642454 |
| pruned_ablation3 | 0.332647388 |
| pruned_ablation4 | 0.365496620 |
| pruned_r1 | 0.331400276 |
| pruned_r1_ablation0 | 0.333209210 |
| pruned_r1_ablation1 | 0.331400276 |
| pruned_r1_ablation2 | 0.331764979 |
| pruned_r1_ablation3 | 0.331400276 |
| pruned_r1_ablation4 | 0.331400276 |
| pruned_r2 | 0.331400276 |
| rebuttal0 | 0.363867543 |
| sens_0_0 | 0.331397546 |
| sens_0_1 | 0.331400276 |
| sens_0_2 | 0.331400242 |
| final_test | 0.338329440 |
