# Incremental Byte-Pair Encoding Tokenization (Baseline Summary)

## 1. Problem Formulation and Related Literature

Byte-Pair Encoding (BPE) defines a vocabulary $\mathcal{V}$ of size $M = 256 + R$ over byte alphabet $\Sigma = \{0, \dots, 255\}$ via priority-ordered merge rules $\mathcal{R} = ((a_0, b_0), \dots, (a_{R-1}, b_{R-1}))$, mapping rule $r$ to token $t = 256 + r$ (`arXiv:1508.07909`, `arXiv:1808.06226`, `arXiv:2207.13870`, `arXiv:2306.16837`, `arXiv:2309.08715`, `arXiv:2402.01035`). Exact streaming incremental BPE (`Jiang & Gong, ICML 2026`, `arXiv:2605.30813`; `Component-Weighted Centroid Search`, `arXiv:2609.40016`) processes one byte $x_n$ per step via `append(x_n)` returning the last token of $\theta(x_{1:n})$, while `tokens()` reconstructs the exact priority-ranked batch BPE tokenization at every byte prefix.

## 2. Baseline Suffix-Automaton & Successor-Tree Transducer (`model.py`)

Using the Aho–Corasick multi-pattern automaton (`10.1145/360825.360855`) and suffix-successor tree provided in `data.py`, the baseline maintains prefix history tokens $H[1..n]$, transitions automaton state on each appended byte, sorts candidate suffix tokens by merge priority, and checks predecessor acceptance `valid(t, n)` by walking upward along successor-tree parent pointers from historical token $H[n - \ell(s(t))]$.

## 3. Benchmark Suites and Evaluation Metrics

`eval.py` verifies 100% prefix-level token-ID equivalence against batch priority-queue BPE across English prose, UTF-8 multilingual text, and source code streams, and measures 7-pass randomized interleaved streaming latency (`ms per 10KB`) with Student-$t$ 95% confidence intervals, predicate microbenchmarks, and multi-scale vocabulary/depth sweeps ($R \in [72, 512], D \in [4, 36]$) against `BaselinePointerBPE`, `CentroidBinarySearchBPE` (`2605.30813`), and `WeightedCentroidSearchBPE` (`2609.40016`).
