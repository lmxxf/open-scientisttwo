# Exact Streaming Incremental Byte-Pair Tokenization

## 1. Problem Formulation

Byte-Pair Encoding (BPE) defines a vocabulary $\mathcal{V}$ of size $M = 256 + R$ over byte alphabet $\Sigma = \{0, \dots, 255\}$ via priority-ordered merge rules $\mathcal{R} = ((a_0, b_0), \dots, (a_{R-1}, b_{R-1}))$, mapping rule $r$ to token $t = 256 + r$ (`arXiv:1508.07909`; `arXiv:1808.06226`; `arXiv:2207.13870`; `arXiv:2306.16837`; `arXiv:2309.08715`; `arXiv:2402.01035`; `Jiang & Gong`, `arXiv:2605.30813`). Exact streaming incremental BPE processes one byte $x_n$ per step via `append(x_n)` returning the final token of the exact batch tokenization $\theta(x_{1:n})$, while `tokens()` reconstructs the complete token sequence $\theta(x_{1:n})$ at any prefix $n$.

## 2. Baseline Method (`model.py`)

Using the Aho-Corasick suffix automaton (`10.1145/360825.360855`) and suffix-successor forest (`SufSucTree`) from `public_api.py`, `model.py` pre-sorts candidate suffix tokens per automaton state in decreasing byte length. Upon receiving byte $x_n$, `append(x_n)` steps the automaton to state $s_n$ and selects the longest candidate token $t$ satisfying predecessor acceptance: either $t < 256$, or the historical token $k = H[n - \ell(\operatorname{suc}(t))]$ climbs parent pointers $u \mapsto \operatorname{suc}(u)$ to reach $a(t)$ with either $k = a(t)$ or $\operatorname{rank}(t) < \operatorname{rank}(c)$ for the immediate child $c$ of $a(t)$ on that path.

## 3. Evaluation Metrics

Evaluation verifies exact prefix-by-prefix token equivalence against batch priority-queue BPE across English text, UTF-8 multilingual text, and source code byte streams, reporting median streaming latency in milliseconds per 10 KB (`mse`), throughput (`MB/s`), initialization time, and paired comparisons against reference incremental BPE implementations.
