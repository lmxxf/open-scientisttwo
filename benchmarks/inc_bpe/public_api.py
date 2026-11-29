"""Public Aho-Corasick suffix automaton and successor forest structures for incremental BPE."""
from collections import deque


class SuffixAutomaton:
    def __init__(self, vocab):
        self.edges = [{}]
        self.fail = [0]
        self.output = [[]]
        for token, word in enumerate(vocab):
            node = 0
            for c in word:
                if c not in self.edges[node]:
                    self.edges[node][c] = len(self.edges)
                    self.edges.append({})
                    self.fail.append(0)
                    self.output.append([])
                node = self.edges[node][c]
            self.output[node].append(token)
        q = deque(self.edges[0].values())
        while q:
            u = q.popleft()
            for c, v in self.edges[u].items():
                f = self.fail[u]
                while f and c not in self.edges[f]:
                    f = self.fail[f]
                self.fail[v] = self.edges[f].get(c, 0)
                self.output[v] = self.output[v] + self.output[self.fail[v]]
                q.append(v)

    def step(self, node, c):
        while node and c not in self.edges[node]:
            node = self.fail[node]
        return self.edges[node].get(c, 0)


class SufSucTree:
    def __init__(self, vocab, rules):
        self.successor = {256 + i: b for i, (_, b) in enumerate(rules)}
        self.children = {i: [] for i in range(len(vocab))}
        for t, parent in self.successor.items():
            self.children[parent].append(t)
