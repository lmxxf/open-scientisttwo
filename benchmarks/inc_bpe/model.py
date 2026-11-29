"""Pointer-based suffix-successor traversal baseline for exact incremental BPE."""
from public_api import SuffixAutomaton, SufSucTree


class IncrementalBPE:
    def __init__(self, vocab, rules, config=None):
        self.vocab = vocab
        self.rules = rules
        self.lengths = tuple(len(w) for w in vocab)
        self.ac = SuffixAutomaton(vocab)
        self.tree = SufSucTree(vocab, rules)
        self.successor = self.tree.successor
        self.pre = {256 + i: a for i, (a, _) in enumerate(rules)}
        self.rank = {256 + i: i for i in range(len(rules))}
        self.candidates = [
            tuple(sorted(out, key=lambda t: -self.lengths[t]))
            for out in self.ac.output
        ]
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
        for t in self.candidates[self.state]:
            if self.valid(t, n):
                self.last.append(t)
                return t
        raise ValueError('no matching token')

    def tokens(self):
        result = []
        n = self.length
        while n:
            t = self.last[n]
            result.append(t)
            n -= self.lengths[t]
        return result[::-1]
