"""Training and evaluation data of one language group, as padded id tensors.

    python -m training.data.dataset --lang-group latin    # encode, check, benchmark

Reads tmp/preprocessed/<lang_group>/ (prepare_dicts.py) and its vocab.json
(training/data/vocab.py). Every row is encoded once and cached in
tmp/preprocessed/<lang_group>/cache/<split>.npz, keyed on the vocabulary hash
and the TSV files' sizes and times; a changed vocabulary or rerun preprocessing
re-encodes.

Training (TrainBatches): rows of train/ (source <src:dict>) and espeak/
(<src:espeak>), drawn with replacement-free cycling within each
(language, source) bucket, so every row is seen before any repeats.
Bucket probabilities:
  - a base language (the BCP 47 primary subtag: es, es-419 and es-MX are one)
    gets weight n^alpha, n = its rows over all variants: dictionary rows plus
    eSpeak NG rows up to what espeak_max lets it draw (all eSpeak rows for a
    language with no dictionary), eSpeak rows counted at espeak_weight (0.5:
    generated labels are worth less than a dictionary's); alpha 0.3 draws
    small languages much more often than their size;
  - no base language gets more than max_share_factor (2) times the even share
    (1 / number of base languages); what is cut goes to the others in
    proportion. With these defaults the largest shares are ps 24.9% in abjad
    (6 languages) and 4.2% in latin (es, fr, sv), the smallest 11.0% (syc) and
    0.9% (egy);
  - its variants split that weight in proportion to their own n^alpha;
  - lang_share fixes a language's share of all draws instead ({ar: 0.1}); the
    others split the rest as they would without that language;
  - shipped_share splits a language's train rows in two, its dictionary's and
    those of train-only sources (no_ship.tsv), and fixes the dictionary rows'
    share of the language's draws ({ar: 0.25}; by default it is their share of
    the rows, under 1% for ar);
  - within a variant, eSpeak NG rows get their share of the rows, capped at
    espeak_max (default 0.5) so a small dictionary is not drowned out by eSpeak
    words (arg: 2.5k dictionary words, 10k eSpeak); a language with no
    dictionary rows (ps) draws only eSpeak rows.
Batches hold up to max_tokens padded ids (batch size x longest sequence):
rows are drawn in pools, sorted by length and cut into batches, so padding is
small, then the batches are shuffled.

Evaluation (EvalSet): valid/dev/test, one entry per word with all its
dictionary variants as references, in each language's infer_source.
Metrics: training/metrics.py (the same as the CharsiuG2P baseline's).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from training.data.vocab import PAD, PRE, UND, load as load_vocab, tag_of   # noqa: E402
from training.preprocessing import own_readings                 # noqa: E402

SPLIT_SOURCE = {'train': 'dict', 'espeak': 'espeak'}   # eval splits: infer_source


# ----------------------------------------------------------------- encoding

class Encoded:
    """All rows of one split, flat: src/tgt ids with offsets, and per row its
    language index, source index and word index (rows of one word share it)."""

    def __init__(self, src, src_off, tgt, tgt_off, lang, source, word_id, words):
        self.src, self.src_off = src, src_off
        self.tgt, self.tgt_off = tgt, tgt_off
        self.lang, self.source, self.word_id = lang, source, word_id
        self.words = words                       # word_id -> word string

    def __len__(self):
        return len(self.lang)

    def src_len(self):
        return np.diff(self.src_off)

    def tgt_len(self):
        return np.diff(self.tgt_off)

    def src_ids(self, i):
        return self.src[self.src_off[i]:self.src_off[i + 1]]

    def tgt_ids(self, i):
        return self.tgt[self.tgt_off[i]:self.tgt_off[i + 1]]


def _files(pre_dir, split):
    d = os.path.join(pre_dir, split)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.tsv'))


def _stamp(files):
    return [[os.path.basename(f), os.path.getsize(f), int(os.path.getmtime(f))] for f in files]


def encode_split(vocab, split, pre_dir=None):
    """Encode (or load from cache) one split -> Encoded."""
    pre_dir = pre_dir or os.path.join(PRE, vocab.lang_group)
    files = _files(pre_dir, split)
    cache = os.path.join(pre_dir, 'cache', f'{split}.npz')
    key = json.dumps({'vocab': vocab.d['hash'], 'files': _stamp(files)})
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z['key']) == key:
            return Encoded(z['src'], z['src_off'], z['tgt'], z['tgt_off'], z['lang'],
                           z['source'], z['word_id'],
                           z['words'].tobytes().decode('utf-8').split('\n'))
    lang_index = {l: i for i, l in enumerate(vocab.data_langs)}
    src, tgt, src_off, tgt_off = [], [], [0], [0]
    lang, source, word_id, words = [], [], [], []
    for path in files:
        bcp = os.path.basename(path)[:-4]
        if bcp not in lang_index:
            continue
        s_name = SPLIT_SOURCE.get(split) or vocab.infer_source[tag_of(vocab, bcp)]
        s_idx = SOURCES_INDEX[s_name]
        prev = None
        with open(path, encoding='utf-8') as f:
            next(f)
            for line in f:
                w, ph, st, ln, tn = line.rstrip('\n').split('\t')
                if w != prev:
                    words.append(w)
                    prev = w
                    head = vocab.encode_word(w, tag_of(vocab, bcp), s_name)
                ids = vocab.encode_target(ph.split(), [int(x) for x in st.split()],
                                          [int(x) for x in ln.split()],
                                          [int(x) for x in tn.split()])
                src.extend(head)
                tgt.extend(ids)
                src_off.append(len(src))
                tgt_off.append(len(tgt))
                lang.append(lang_index[bcp])
                source.append(s_idx)
                word_id.append(len(words) - 1)
    e = Encoded(np.asarray(src, np.int16), np.asarray(src_off, np.int64),
                np.asarray(tgt, np.int16), np.asarray(tgt_off, np.int64),
                np.asarray(lang, np.int16), np.asarray(source, np.int8),
                np.asarray(word_id, np.int32), words)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache + '.tmp.npz', key=np.asarray(key), src=e.src, src_off=e.src_off, tgt=e.tgt,
             tgt_off=e.tgt_off, lang=e.lang, source=e.source, word_id=e.word_id,
             words=np.frombuffer('\n'.join(words).encode('utf-8'), np.uint8))
    os.replace(cache + '.tmp.npz', cache)
    return e


SOURCES_INDEX = {'dict': 0, 'espeak': 1}


def collate(enc_list, rows, vocab):
    """[(Encoded, row index)] -> dict of padded LongTensors.

    src      (B, S)  encoder ids, <pad> = 0
    tgt_in   (B, T)  <bos> + target          (decoder input, teacher forcing)
    tgt_out  (B, T)  target + <eos>          (what the decoder must predict)
    lang     (B,)    language index (vocab.data_langs)
    """
    srcs = [e.src_ids(i) for e, i in zip(enc_list, rows)]
    tgts = [e.tgt_ids(i) for e, i in zip(enc_list, rows)]
    B = len(rows)
    S = max(len(s) for s in srcs)
    T = max(len(t) for t in tgts) + 1
    src = np.full((B, S), PAD, np.int64)
    tin = np.full((B, T), PAD, np.int64)
    tout = np.full((B, T), PAD, np.int64)
    for b, (s, t) in enumerate(zip(srcs, tgts)):
        src[b, :len(s)] = s
        tin[b, 0] = vocab.bos
        tin[b, 1:len(t) + 1] = t
        tout[b, :len(t)] = t
        tout[b, len(t)] = vocab.eos
    lang = np.asarray([e.lang[i] for e, i in zip(enc_list, rows)], np.int64)
    return {'src': torch.from_numpy(src), 'tgt_in': torch.from_numpy(tin),
            'tgt_out': torch.from_numpy(tout), 'lang': torch.from_numpy(lang)}


# ----------------------------------------------------------------- training

def _no_ship(lang_group, lang):
    """Train words of `lang` that come from train-only sources (prepare_dicts.EXTRA_SOURCES, ship=False)."""
    out = set()
    with open(os.path.join(PRE, lang_group, 'no_ship.tsv'), encoding='utf-8') as f:
        for line in f:
            l, w, _ = line.rstrip('\n').split('\t')
            if l == lang:
                out.add(w)
    return out


class TrainBatches:
    """Endless iterator of training batches; see the module docstring."""

    def __init__(self, vocab, alpha=0.3, espeak_max=0.5, espeak_weight=0.5,
                 max_share_factor=2.0, max_tokens=16384,
                 max_src=64, max_tgt=96, pool_batches=64, seed=0, verbose=True, langs=None,
                 tag_dropout=0.0, own_repeat=1, lang_share=None, shipped_share=None):
        """langs: train only on these languages (vocab codes); None = all. The
        vocabulary, and so the model's sizes, stay the group's.
        tag_dropout: this share of the rows gets the tag <lang:und> instead of its
        language's (fallback model: it learns to read words of an unknown language).
        own_repeat: the rows of sources/own_readings.tsv count this many times, so a short
        fine-tune learns those few words among hundreds of thousands."""
        if tag_dropout and UND not in vocab.langs:
            raise ValueError(f'tag_dropout: {vocab.lang_group} has no <lang:{UND}>')
        self.tag_dropout = tag_dropout
        self.vocab = vocab
        self.max_tokens = max_tokens
        self.pool_batches = pool_batches
        self.rng = np.random.default_rng(seed)
        self.parts = [encode_split(vocab, 'train'), encode_split(vocab, 'espeak')]
        self.buckets = []          # (part index, row indices)
        keep_stats = defaultdict(int)
        rows_by = defaultdict(dict)   # lang -> {source: rows}
        for p, e in enumerate(self.parts):
            ok = (e.src_len() <= max_src) & (e.tgt_len() + 1 <= max_tgt)
            keep_stats['too_long'] += int((~ok).sum())
            for li in np.unique(e.lang):
                idx = np.nonzero((e.lang == li) & ok)[0]
                if langs and vocab.langs[li] not in langs:
                    continue
                if own_repeat > 1:
                    own = own_readings.load().get(vocab.langs[li], {})
                    mine = [i for i in idx if e.words[e.word_id[i]] in own]
                    idx = np.concatenate([idx, np.repeat(np.asarray(mine, idx.dtype), own_repeat - 1)])
                if len(idx):
                    rows_by[vocab.langs[li]][p] = idx
        self.probs, self.names = [], []
        # Rows a language is weighted by: its dictionary rows, plus eSpeak rows up
        # to the share espeak_max lets it draw (all of them with no dictionary),
        # counted at espeak_weight.
        def n_eff(d):
            n_dict, n_esp = len(d.get(0, ())), len(d.get(1, ()))
            if n_dict:
                n_esp = min(n_esp, n_dict * espeak_max / max(1e-9, 1 - espeak_max))
            return n_dict + espeak_weight * n_esp
        base_rows = defaultdict(float)
        for l, d in rows_by.items():
            base_rows[l.split('-')[0]] += n_eff(d)
        variant_w = {l: n_eff(d) ** alpha for l, d in rows_by.items()}
        base_sum = defaultdict(float)
        for l, w in variant_w.items():
            base_sum[l.split('-')[0]] += w
        base_p = {b: n ** alpha for b, n in base_rows.items()}
        total = sum(base_p.values())
        base_p = {b: x / total for b, x in base_p.items()}
        if max_share_factor:
            cap = max_share_factor / len(base_p)
            while True:                       # cap, hand the excess to the rest
                over = {b for b, x in base_p.items() if x > cap + 1e-12}
                if not over or len(over) == len(base_p):
                    break
                free = sum(x for b, x in base_p.items() if b not in over)
                rest = 1 - cap * len(over)
                base_p = {b: cap if b in over else x * rest / free for b, x in base_p.items()}
        fixed = {b: s for b, s in (lang_share or {}).items() if b in base_p}
        if fixed and len(fixed) < len(base_p):
            others = {b: n ** alpha for b, n in base_rows.items() if b not in fixed}
            total = sum(others.values())
            others = {b: x / total for b, x in others.items()}
            if max_share_factor:                  # the same cap, among the others
                cap = max_share_factor / len(others)
                while True:
                    over = {b for b, x in others.items() if x > cap + 1e-12}
                    if not over or len(over) == len(others):
                        break
                    free = sum(x for b, x in others.items() if b not in over)
                    rest = 1 - cap * len(over)
                    others = {b: cap if b in over else x * rest / free for b, x in others.items()}
            left = 1 - sum(fixed.values())
            base_p = {**{b: x * left for b, x in others.items()}, **fixed}
        for l in sorted(rows_by):
            base = l.split('-')[0]
            p_lang = base_p[base] * variant_w[l] / base_sum[base]
            d = rows_by[l]
            n_dict, n_esp = len(d.get(0, ())), len(d.get(1, ()))
            esp_share = 1.0 if not n_dict else min(n_esp / (n_dict + n_esp), espeak_max)
            for p, share in ((0, 1 - esp_share), (1, esp_share)):
                if p not in d or share <= 0:
                    continue
                parts = [(('dict', 'espeak')[p], d[p], share)]
                want = (shipped_share or {}).get(l)
                if p == 0 and want is not None:
                    e = self.parts[0]
                    hidden = _no_ship(vocab.lang_group, l)
                    ship = np.asarray([e.words[e.word_id[i]] not in hidden for i in d[p]], bool)
                    if ship.any() and not ship.all():
                        parts = [('dict', d[p][ship], share * want), ('train-only', d[p][~ship], share * (1 - want))]
                for name, idx, s in parts:
                    self.buckets.append((p, idx))
                    self.probs.append(p_lang * s)
                    self.names.append((l, name))
        self.probs = np.asarray(self.probs) / sum(self.probs)
        self.perm = [self.rng.permutation(len(idx)) for _, idx in self.buckets]
        self.pos = [0] * len(self.buckets)
        if not self.buckets:
            raise ValueError(f'no training rows for langs {langs}')
        self.too_long = keep_stats['too_long']
        if verbose:
            print(f'TrainBatches: {sum(len(e) for e in self.parts):,} rows, '
                  f'{self.too_long} over max_src {max_src} / max_tgt {max_tgt} left out, '
                  f'{len(self.buckets)} buckets')

    def mix(self):
        """{(lang, source): (probability, rows)} for reports."""
        return {n: (float(p), len(b[1])) for n, p, b in zip(self.names, self.probs, self.buckets)}

    def _draw(self, k):
        counts = self.rng.multinomial(k, self.probs)
        out = []
        for bi in np.nonzero(counts)[0]:
            p, idx = self.buckets[bi]
            take = []
            need = counts[bi]
            while need:
                perm, pos = self.perm[bi], self.pos[bi]
                n = min(need, len(perm) - pos)
                take.append(idx[perm[pos:pos + n]])
                pos += n
                need -= n
                if pos == len(perm):
                    self.perm[bi] = self.rng.permutation(len(idx))
                    pos = 0
                self.pos[bi] = pos
            out.extend((p, r) for r in np.concatenate(take))
        return out

    def __iter__(self):
        return self

    def __next__(self):
        if not getattr(self, '_queue', None):
            self._queue = self._fill()
        rows = self._queue.pop()
        batch = collate([self.parts[p] for p, _ in rows], [r for _, r in rows], self.vocab)
        if self.tag_dropout:                              # position 0 is the language tag
            drop = torch.from_numpy(self.rng.random(len(rows)) < self.tag_dropout)
            batch['src'][drop, 0] = self.vocab.in_index[f'<lang:{UND}>']
        return batch

    def _fill(self):
        # Pool of rows ~ pool_batches batches of average length, sorted by length.
        mean_len = 24
        pool = self._draw(self.pool_batches * max(1, self.max_tokens // mean_len))
        lens = np.asarray([max(self.parts[p].src_off[r + 1] - self.parts[p].src_off[r],
                               self.parts[p].tgt_off[r + 1] - self.parts[p].tgt_off[r] + 1)
                           for p, r in pool])
        order = np.argsort(lens, kind='stable')
        batches, cur, longest = [], [], 0
        for i in order:
            L = max(longest, int(lens[i]))
            if cur and L * (len(cur) + 1) > self.max_tokens:
                batches.append(cur)
                cur, L = [], int(lens[i])
            cur.append(pool[i])
            longest = L
        if cur:
            batches.append(cur)
        self.rng.shuffle(batches)
        return batches


# ----------------------------------------------------------------- evaluation

class EvalSet:
    """One evaluation split: unique words with their reference variants."""

    def __init__(self, vocab, split, langs=None):
        self.vocab = vocab
        self.split = split
        self.enc = encode_split(vocab, split)
        e = self.enc
        first = np.ones(len(e), bool)
        first[1:] = e.word_id[1:] != e.word_id[:-1]
        if langs:                                        # only these languages' words
            first &= np.isin(e.lang, [vocab.data_langs.index(l) for l in langs])
        self.rows = np.nonzero(first)[0]                 # one row per word
        self.refs = defaultdict(list)                    # word_id -> [target ids]
        for i in range(len(e)):
            self.refs[int(e.word_id[i])].append(e.tgt_ids(i).tolist())

    def langs(self):
        return [self.vocab.data_langs[i] for i in np.unique(self.enc.lang[self.rows])]

    def batches(self, lang=None, batch_size=512):
        """Yield (batch dict, word ids) in length order (src and lang only matter)."""
        e = self.enc
        rows = self.rows
        if lang is not None:
            rows = rows[e.lang[rows] == self.vocab.data_langs.index(lang)]
        rows = rows[np.argsort(e.src_len()[rows], kind='stable')]
        for i in range(0, len(rows), batch_size):
            r = rows[i:i + batch_size]
            yield collate([e] * len(r), r, self.vocab), [int(e.word_id[x]) for x in r]

    def word(self, wid):
        return self.enc.words[wid]


# score() and edit_distance() live in training/metrics.py.
from training.metrics import edit_distance, score   # noqa: E402,F401


# ----------------------------------------------------------------- check

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', required=True)
    ap.add_argument('--batches', type=int, default=2000, help='batches to time')
    ap.add_argument('--max-tokens', type=int, default=16384)
    a = ap.parse_args()
    v = load_vocab(a.lang_group)
    pre_dir = os.path.join(PRE, a.lang_group)

    # 1. Encoding is lossless: decode every row back to its TSV columns.
    t0 = time.time()
    for split in ('train', 'espeak', 'valid', 'dev', 'test'):
        e = encode_split(v, split)
        n_unk = int((e.src == v.unk).sum())
        bad = 0
        it = iter(range(len(e)))
        for path in _files(pre_dir, split):
            if os.path.basename(path)[:-4] not in v.data_langs:
                continue
            with open(path, encoding='utf-8') as f:
                next(f)
                for line in f:
                    i = next(it)
                    _, ph, st, ln, tn = line.rstrip('\n').split('\t')
                    want = (ph.split(), [int(x) for x in st.split()],
                            [int(x) for x in ln.split()], [int(x) for x in tn.split()])
                    bad += v.decode_target(e.tgt_ids(i)) != want
        print(f'{split:6} {len(e):>9,} rows {len(e.words):>9,} words  round-trip failures {bad}  '
              f'<unk> chars {n_unk}  max src {e.src_len().max() if len(e) else 0} '
              f'tgt {e.tgt_len().max() if len(e) else 0}  ({time.time() - t0:.0f}s)')

    # 2. Mix and throughput.
    tb = TrainBatches(v, max_tokens=a.max_tokens)
    mix = tb.mix()
    lang_p = defaultdict(float)
    for (l, s), (p, _) in mix.items():
        lang_p[l] += p
    print('sampling share per language (eSpeak share in brackets):')
    print('  ' + ', '.join(f'{l} {100 * p:.1f}'
                           + (f' [{100 * mix[(l, "espeak")][0] / p:.0f}]' if (l, 'espeak') in mix else '')
                           for l, p in sorted(lang_p.items(), key=lambda x: -x[1])))
    t0 = time.time()
    n_rows = n_pad = n_tok = 0
    seen = defaultdict(int)
    for _ in range(a.batches):
        b = next(tb)
        n_rows += len(b['lang'])
        n_tok += b['src'].numel() + b['tgt_out'].numel()
        n_pad += int((b['src'] == PAD).sum() + (b['tgt_out'] == PAD).sum())
        for li in b['lang'].tolist():
            seen[v.langs[li]] += 1
    dt = time.time() - t0
    print(f'{a.batches} batches in {dt:.1f}s: {n_rows / dt:,.0f} rows/s, '
          f'{n_rows / a.batches:.0f} rows/batch, padding {100 * n_pad / n_tok:.1f}%')
    drift = max(abs(seen[l] / n_rows - p) for l, p in lang_p.items())
    print(f'drawn vs. planned language share: largest difference {100 * drift:.2f} points')

    # 3. Evaluation set and scoring against itself (must be 100%).
    ev = EvalSet(v, 'valid')
    tot = defaultdict(int)
    for batch, wids in ev.batches():
        for wid in wids:
            for k, x in score(v, ev.refs[wid][0] + [v.eos], ev.refs[wid]).items():
                tot[k] += x
    print(f'valid: {tot["n"]:,} words in {len(ev.langs())} languages; '
          f'reference scored against itself: wa_all {100 * tot["all"] / tot["n"]:.1f}%')
    ex = ev.rows[0]
    print('example:', ev.word(int(ev.enc.word_id[ex])), '->',
          [v.in_tokens[i] for i in ev.enc.src_ids(ex)], '->', v.to_ipa(ev.enc.tgt_ids(ex)))


if __name__ == '__main__':
    main()
