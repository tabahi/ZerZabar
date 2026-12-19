"""Letter-to-sound alignment: which sounds each letter of a word stands for.

The models read a whole word and say nothing about which letter gave which sound. This finds it afterwards, from the
word and its phonemes, so that a mark on a letter can reach the right sound. It is a many-to-many alignment: a word is
cut into chunks, each one letter (silent, one sound or two: e in lane, x = k s) or two letters with one sound (sh, ea).
The chunk probabilities are learned from a dictionary by EM (scripts/build_alignment.py), stored in
mappings/align_<lang>.json, and the best cut of a word is found by Viterbi. Nothing here is language-specific.

    a = Aligner.load('en')
    a.align('phase', ['f', 'e', 'ɪ', 'z'])     # [[0], [0], [1, 2], [3], [3]]   sounds of each letter (ph = f, se = z)
"""
import json
import math
import os

from .ipa import is_vowel

FORMAT = 'zerzabar-alignment/1'
CHUNKS = ((1, 0), (1, 1), (1, 2), (2, 1))        # (letters, sounds)
# more shapes where spelling needs them: a doubled consonant and its vowel on one Arabic letter; sch, eau
MORE_CHUNKS = {'ar': ((1, 3),), 'ur': ((1, 3),), 'de': ((3, 1),), 'fr': ((3, 1),)}
FLOOR = math.log(1e-12)
MAPPINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mappings')


def _key(letters, phones):
    return letters + '|' + ' '.join(phones)


def _cells(word, ph, shapes):
    """Every chunk any cut of the word could use: (i, j, di, dj, key), in order of i, j."""
    n, m = len(word), len(ph)
    for i in range(n + 1):
        for j in range(m + 1):
            for di, dj in shapes:
                if i + di <= n and j + dj <= m:
                    yield i, j, di, dj, _key(word[i:i + di], ph[j:j + dj])


def train(pairs, iterations=12, silent=0.3, digraph=0.3, log=None, more=(), vowels_follow=False):
    """[(word, phonemes)] -> {chunk: log probability}. `silent` and `digraph` scale the probability of a silent
    letter and of a two-letter chunk: without them EM prefers few, large chunks. `vowels_follow`: a short vowel is
    written on the consonant before it (Arabic script), so a letter's vowel + consonant is made unlikely."""
    weight = {(1, 0): silent, (1, 1): 1.0, (1, 2): silent, (2, 1): digraph, (1, 3): silent * silent,
              (3, 1): digraph * digraph}
    shapes = CHUNKS + tuple(more)

    def scale(k):
        letters, sounds = k.split('|')
        sounds = sounds.split()
        late = vowels_follow and len(letters) == 1 and len(sounds) > 1 and is_vowel(sounds[0]) \
            and not is_vowel(sounds[1])
        return weight[len(letters), len(sounds)] * (0.02 if late else 1.0)
    pairs = [(w, tuple(p)) for w, p in pairs]
    # start: every chunk that could occur, more where letter and sound sit at the same place in the word
    count = {}
    for w, p in pairs:
        for i, j, di, dj, k in _cells(w, p, shapes):
            d = abs((i + di / 2) / len(w) - (j + dj / 2) / max(len(p), 1))
            count[k] = count.get(k, 0.0) + scale(k) * math.exp(-8 * d)
    for it in range(iterations):
        total = sum(count.values())
        prob = {k: c / total for k, c in count.items()}
        count, ll = {}, 0.0
        for w, p in pairs:
            cells = [(i, j, i + di, j + dj, k, prob.get(k, 0.0) * scale(k)) for i, j, di, dj, k in _cells(w, p, shapes)]
            end = (len(w), len(p))
            fwd, bwd = {(0, 0): 1.0}, {end: 1.0}
            for i, j, a, b, k, q in cells:
                if (i, j) in fwd:
                    fwd[a, b] = fwd.get((a, b), 0.0) + fwd[i, j] * q
            for i, j, a, b, k, q in reversed(cells):
                if (a, b) in bwd:
                    bwd[i, j] = bwd.get((i, j), 0.0) + bwd[a, b] * q
            z = fwd.get(end, 0.0)
            if not z:
                continue
            ll += math.log(z)
            for i, j, a, b, k, q in cells:
                c = fwd.get((i, j), 0.0) * q * bwd.get((a, b), 0.0) / z
                if c:
                    count[k] = count.get(k, 0.0) + c
        if log:
            log(f'iteration {it + 1}: log likelihood {ll:.0f}')
    total = sum(count.values())
    return {k: round(math.log(c * scale(k) / total), 3)
            for k, c in count.items() if c >= 0.5}


class Aligner:
    def __init__(self, table, shapes=CHUNKS):
        self.table, self.shapes = table, shapes

    @classmethod
    def load(cls, lang, folder=MAPPINGS):
        """The aligner of a language (of fr for fr-CA), or None when it has no table."""
        path = os.path.join(folder, f'align_{lang}.json')
        if not os.path.exists(path):
            path = os.path.join(folder, f'align_{lang.split("-")[0]}.json')
        if not os.path.exists(path):
            return None
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if d.get('format') != FORMAT:
            raise ValueError(f'{path}: not a {FORMAT} table')
        return cls(d['chunks'], CHUNKS + tuple(map(tuple, d.get('more', ()))))

    def align(self, word, phones):
        """A word (normalized, as the dictionary spells it) and its phonemes -> for each letter the indices of
        its sounds, [] for a silent letter. None if no cut fits (far more sounds than letters)."""
        best = {(0, 0): (0.0, None)}
        for i, j, di, dj, k in _cells(word, tuple(phones), self.shapes):
            if (i, j) not in best:
                continue
            # a chunk the dictionary never showed still cuts, so that any word aligns
            s = best[i, j][0] + self.table.get(k, FLOOR * (di + dj))
            to = (i + di, j + dj)
            if to not in best or s > best[to][0]:
                best[to] = (s, (i, j))
        node = (len(word), len(phones))
        if node not in best:
            return None
        out = [[] for _ in word]
        while best[node][1]:
            prev = best[node][1]
            for i in range(prev[0], node[0]):
                out[i] = list(range(prev[1], node[1]))
            node = prev
        return out
