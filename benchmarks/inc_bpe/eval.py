import argparse
import bisect
import json
import math
import random
import statistics
import time
from pathlib import Path
from data import reference, streams, vocabulary
from model import IncrementalBPE
from public_api import SuffixAutomaton, SufSucTree


def make_pointer_baseline(vocab, rules):
    class _PointerBPE:
        def __init__(self):
            self.lengths = tuple(len(w) for w in vocab)
            self.ac = SuffixAutomaton(vocab)
            self.tree = SufSucTree(vocab, rules)
            self.successor = self.tree.successor
            self.pre = {256 + i: a for i, (a, _) in enumerate(rules)}
            self.rank = {256 + i: i for i in range(len(rules))}
            self.cands = [tuple(sorted(out, key=lambda t: -self.lengths[t])) for out in self.ac.output]
            self.state = 0
            self.last = [None]
            self.length = 0

        def valid(self, t, n):
            if t < 256:
                return True
            off = self.lengths[self.successor[t]]
            if n <= off:
                return False
            k = self.last[n - off]
            pre = self.pre[t]
            child = None
            while k != pre and k in self.successor:
                child = k
                k = self.successor[k]
            return k == pre and (child is None or self.rank[t] < self.rank[child])

        def append(self, byte):
            self.state = self.ac.step(self.state, byte)
            self.length += 1
            n = self.length
            for t in self.cands[self.state]:
                if self.valid(t, n):
                    self.last.append(t)
                    return t
            raise ValueError('no token')

    return _PointerBPE()


def make_centroid_binary_bpe(vocab, rules):
    class _CentroidBPE:
        def __init__(self):
            self.lengths = tuple(len(w) for w in vocab)
            self.ac = SuffixAutomaton(vocab)
            self.tree = SufSucTree(vocab, rules)
            self.pre = {256 + i: a for i, (a, _) in enumerate(rules)}
            self.rank = {256 + i: i for i in range(len(rules))}
            self.left = {}
            self.right = {}
            clock = [0]

            def visit(u):
                self.left[u] = clock[0]
                clock[0] += 1
                for ch in self.tree.children[u]:
                    visit(ch)
                self.right[u] = clock[0]

            for root in range(256):
                visit(root)

            self.child_starts = {u: [self.left[c] for c in self.tree.children[u]] for u in range(len(vocab))}
            self.cands = [tuple(sorted(out, key=lambda t: -self.lengths[t])) for out in self.ac.output]
            self.state = 0
            self.last = [None]
            self.length = 0

        def valid(self, t, n):
            if t < 256:
                return True
            off = self.lengths[self.tree.successor[t]]
            if n <= off:
                return False
            k = self.last[n - off]
            a = self.pre[t]
            lk = self.left[k]
            if lk == self.left[a]:
                return True
            if not (self.left[a] < lk < self.right[a]):
                return False
            idx = bisect.bisect_right(self.child_starts[a], lk) - 1
            child = self.tree.children[a][idx]
            return self.rank[t] < self.rank[child]

        def append(self, byte):
            self.state = self.ac.step(self.state, byte)
            self.length += 1
            n = self.length
            for t in self.cands[self.state]:
                if self.valid(t, n):
                    self.last.append(t)
                    return t
            raise ValueError('no token')

    return _CentroidBPE()


def make_explicit_set_bpe(vocab, rules):
    class _SetBPE:
        def __init__(self):
            self.lengths = tuple(len(w) for w in vocab)
            self.ac = SuffixAutomaton(vocab)
            tree = SufSucTree(vocab, rules)
            self.successor = tree.successor
            self.pre = {256 + i: a for i, (a, _) in enumerate(rules)}
            self.rank = {256 + i: i for i in range(len(rules))}
            self.accept = {}
            for t, pre in self.pre.items():
                acc = {pre}
                for c in tree.children[pre]:
                    if self.rank[t] < self.rank[c]:
                        stack = [c]
                        while stack:
                            u = stack.pop()
                            acc.add(u)
                            stack.extend(tree.children[u])
                self.accept[t] = frozenset(acc)
            self.cands = [tuple(sorted(out, key=lambda t: -self.lengths[t])) for out in self.ac.output]
            self.state = 0
            self.last = [None]
            self.length = 0

        def append(self, byte):
            self.state = self.ac.step(self.state, byte)
            self.length += 1
            n = self.length
            for t in self.cands[self.state]:
                if t < 256:
                    self.last.append(t)
                    return t
                off = self.lengths[self.successor[t]]
                if n > off and self.last[n - off] in self.accept[t]:
                    self.last.append(t)
                    return t
            raise ValueError('no token')

    return _SetBPE()


def check_exact_prefixes(raw, vocab, rules, config):
    model = IncrementalBPE(vocab, rules, config)
    for n, c in enumerate(raw, 1):
        ret = model.append(c)
        actual = model.tokens()
        expected = reference(raw[:n], rules)
        if actual != expected or ret != expected[-1] or b''.join(vocab[t] for t in actual) != raw[:n]:
            raise ValueError(f'exact prefix BPE mismatch at byte {n}')


def run(mode, split, extra, config):
    vocab, rules = vocabulary()
    texts = streams(mode, split, extra)
    for raw in texts:
        check_exact_prefixes(raw, vocab, rules, config)

    size = sum(len(raw) for raw in texts)
    rng = random.Random(101 if split == 'validation' else 202)
    n_passes = 7

    init_samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = IncrementalBPE(vocab, rules, config)
        init_samples.append((time.perf_counter() - t0) * 1000.0)
    init_ms = statistics.median(init_samples)

    method_names = ['selected', 'pointer_bpe', 'centroid_bpe', 'explicit_set_bpe']
    samples = {k: [] for k in method_names}
    recon_times = []

    for _ in range(n_passes):
        order = list(method_names)
        rng.shuffle(order)
        for name in order:
            if name == 'selected':
                models = [IncrementalBPE(vocab, rules, config) for _ in texts]
            elif name == 'pointer_bpe':
                models = [make_pointer_baseline(vocab, rules) for _ in texts]
            elif name == 'centroid_bpe':
                models = [make_centroid_binary_bpe(vocab, rules) for _ in texts]
            else:
                models = [make_explicit_set_bpe(vocab, rules) for _ in texts]

            t0 = time.perf_counter()
            for m, raw in zip(models, texts):
                for c in raw:
                    m.append(c)
            dt = time.perf_counter() - t0
            samples[name].append(dt / size * 1e7)

            if name == 'selected':
                r0 = time.perf_counter()
                for m in models:
                    _ = m.tokens()
                recon_times.append((time.perf_counter() - r0) * 1e6)

    sel_samples = samples['selected']
    latency = statistics.median(sel_samples)
    seconds = latency * size / 1e7
    t_crit = 2.4469
    lat_std = statistics.stdev(sel_samples) if len(sel_samples) > 1 else 0.0
    lat_ci95 = t_crit * lat_std / math.sqrt(len(sel_samples))

    def _base_entry(b_name):
        b_s = samples[b_name]
        b_med = statistics.median(b_s)
        diffs = [b - s for b, s in zip(b_s, sel_samples)]
        d_sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        return dict(
            mse=round(b_med, 6),
            latency_ms_per_10kb=round(b_med, 6),
            paired_delta_mean_ms=round(statistics.mean(diffs), 6),
            paired_delta_t95_ci_ms=round(t_crit * d_sd / math.sqrt(len(diffs)), 6),
        )

    return dict(
        mse=latency,
        latency_ms_per_10kb=latency,
        latency_mean_ms_per_10kb=statistics.mean(sel_samples),
        latency_student_t95_ci_ms_per_10kb=lat_ci95,
        throughput_mb_s=size / max(seconds, 1e-12) / 1e6,
        init_construction_ms=init_ms,
        tokens_reconstruction_us=statistics.median(recon_times),
        baselines=dict(
            pointer_bpe=_base_entry('pointer_bpe'),
            centroid_bpe=_base_entry('centroid_bpe'),
            explicit_set_bpe=_base_entry('explicit_set_bpe'),
        ),
        bytes=size,
        prefixes_checked=size,
        exact=True,
        timing_repeats=n_passes,
        mode=mode,
        split=split,
        extra=extra,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['subset', 'full'], required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--extra', action='store_true')
    p.add_argument('--config', default='config.json')
    a = p.parse_args()
    print(json.dumps(run(a.mode, a.split, a.extra, json.loads(Path(a.config).read_text()))))
