"""Word-level G2P metrics, the same as the CharsiuG2P baseline's (training/eval/baseline_charsiu.py).

A word is right if the prediction matches ANY of its reference variants.

    wa_ph     word accuracy on tokens only
    wa_ph_st  tokens and stress
    wa_all    tokens, stress, length and tone (the full label)
    per       phone error rate on tokens: edit distance to the closest variant,
              summed, over the summed length of those variants
    wa_rep    wa_all over the words whose reference has the same phone twice in a
              row (r r, e e): the case a CTC decoder can lose by merging them

Macro averages are over languages (each language counts once), micro over words.
"""
from collections import defaultdict

KEYS = ('n', 'ph', 'ph_st', 'all', 'edits', 'ref_len', 'rep_n', 'rep_all')


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def has_repeat(ph):
    return any(a == b for a, b in zip(ph, ph[1:]))


def score(vocab, pred_ids, ref_ids_list):
    """Predicted output ids vs. the reference variants (output ids) -> counts of one word."""
    p = vocab.decode_target(pred_ids)
    refs = [vocab.decode_target(r) for r in ref_ids_list]
    al = any(p == r for r in refs)
    d, rl = min((edit_distance(p[0], r[0]), len(r[0])) for r in refs)
    rep = any(has_repeat(r[0]) for r in refs)
    return {'n': 1, 'ph': int(any(p[0] == r[0] for r in refs)),
            'ph_st': int(any(p[:2] == r[:2] for r in refs)), 'all': int(al),
            'edits': d, 'ref_len': rl, 'rep_n': int(rep), 'rep_all': int(rep and al)}


class Tally:
    """Counts per language; rates per language, macro and micro."""

    def __init__(self):
        self.t = defaultdict(lambda: dict.fromkeys(KEYS, 0))

    def add(self, lang, counts):
        for k, v in counts.items():
            self.t[lang][k] += v

    @staticmethod
    def rates(c):
        n = max(c['n'], 1)
        return {'wa_ph': 100 * c['ph'] / n, 'wa_ph_st': 100 * c['ph_st'] / n,
                'wa_all': 100 * c['all'] / n, 'per': 100 * c['edits'] / max(c['ref_len'], 1),
                'wa_rep': 100 * c['rep_all'] / c['rep_n'] if c['rep_n'] else float('nan'),
                'n': c['n'], 'rep_n': c['rep_n']}

    def per_lang(self):
        return {l: self.rates(c) for l, c in sorted(self.t.items())}

    def micro(self):
        tot = dict.fromkeys(KEYS, 0)
        for c in self.t.values():
            for k in KEYS:
                tot[k] += c[k]
        return self.rates(tot)

    def macro(self, langs=None):
        """Mean over languages (only `langs`, if given and present)."""
        pl = self.per_lang()
        if langs:
            pl = {l: r for l, r in pl.items() if l in langs}
        out = {}
        for k in ('wa_ph', 'wa_ph_st', 'wa_all', 'per', 'wa_rep'):
            vals = [r[k] for r in pl.values() if r[k] == r[k]]          # skip nan
            out[k] = sum(vals) / len(vals) if vals else float('nan')
        return out
