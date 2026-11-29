"""Ranked byte BPE vocabulary, evaluation byte streams, and independent batch reference."""
from collections import Counter
import heapq
import random
from public_api import SuffixAutomaton, SufSucTree

CORPUS = [
    'the quick brown fox and the tokenizer stream. ',
    '增量分词保持每个前缀完全一致。中文编码测试。',
    'def encode(data):\n    return [token for token in data]\n',
]


def vocabulary():
    encoded = [list(t.encode()) for t in CORPUS]
    vocab = [bytes([i]) for i in range(256)]
    rules = []
    for _ in range(72):
        counts = Counter(pair for seq in encoded for pair in zip(seq, seq[1:]))
        valid = [p for p in counts if vocab[p[0]] + vocab[p[1]] not in vocab]
        if not valid:
            break
        pair = min(valid, key=lambda p: (-counts[p], p))
        new = len(vocab)
        vocab.append(vocab[pair[0]] + vocab[pair[1]])
        rules.append(pair)
        for seq in encoded:
            i = 0
            while i < len(seq) - 1:
                if tuple(seq[i:i + 2]) == pair:
                    seq[i:i + 2] = [new]
                else:
                    i += 1
    if any(reference(v, rules) != [i] for i, v in enumerate(vocab)):
        raise ValueError('noncanonical vocabulary')
    return vocab, rules


def streams(mode, split, extra=False):
    rng = random.Random((410 if split == 'validation' else 991) + (10000 if extra else 0))
    size = 160 if mode == 'subset' else 768
    return [
        (''.join(rng.choice(CORPUS[i].splitlines(keepends=True)) for _ in range(80))).encode()[:size]
        for i in range(3)
    ]


def reference(raw, rules):
    ids = list(raw)
    n = len(ids)
    if not n:
        return []
    nxt = list(range(1, n)) + [-1]
    prev = [-1] + list(range(n - 1))
    alive = [True] * n
    heap = []
    ranks = {pair: (i, 256 + i) for i, pair in enumerate(rules)}

    def push(i):
        if i < 0 or not alive[i]:
            return
        j = nxt[i]
        if j >= 0 and (ids[i], ids[j]) in ranks:
            rank, t = ranks[(ids[i], ids[j])]
            heapq.heappush(heap, (rank, i, j, ids[i], ids[j], t))

    for i in range(n):
        push(i)
    while heap:
        rank, i, j, a, b, t = heapq.heappop(heap)
        if not alive[i] or not alive[j] or nxt[i] != j or ids[i] != a or ids[j] != b:
            continue
        ids[i] = t
        alive[j] = False
        nxt[i] = nxt[j]
        if nxt[j] >= 0:
            prev[nxt[j]] = i
        push(prev[i])
        push(i)
    return [t for i, t in enumerate(ids) if alive[i]]
