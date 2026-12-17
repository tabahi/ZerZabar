"""Build the vocabulary of one language group's G2P model.

    python -m training.data.vocab --lang-group latin      # writes vocab.json

Reads tmp/preprocessed/<lang_group>/{meta.json,chars.tsv} (prepare_dicts.py) and
writes tmp/preprocessed/<lang_group>/vocab.json. The format and the encoding are
described in model/vocab.py, which loads it.

- A character is in the input vocabulary if it occurs at least --min-char-count
  times in train + espeak words (rarer ones are mostly foreign: Cyrillic in
  latin); any other character is <unk>.
- Every local token is in the output vocabulary, used or not, so ids follow the
  frozen inventory; <blank> SIL noise <unk> are not (no training row has them).
  Tone tokens (Chao letters) are added only for tones the group's data uses.
- The fallback model (meta.json has 'heldout', prepare_fallback.py) gets one more
  language, 'und' (undetermined): the tag of any language it has no tag for. Its
  held-out languages have no tag of their own and are encoded as 'und'.
"""
import argparse
import hashlib
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from zerzabar.vocab import (IN_SPECIALS, LENGTH, NOT_OUTPUT, OUT_SPECIALS,   # noqa: E402,F401
                         PAD, SOURCES, STRESS, Vocab, chao)

PRE = os.path.join(REPO, 'tmp', 'preprocessed')


UND = 'und'


def load(lang_group):
    """The group's Vocab, from tmp/preprocessed/<lang_group>/vocab.json.

    `data_langs` are the languages with data files: vocab.langs, then the held-out
    languages of the fallback model. Language indices of encoded data point into it."""
    v = Vocab.load(os.path.join(PRE, lang_group, 'vocab.json'))
    v.heldout = [l for ls in (v.d.get('heldout') or {}).values() for l in ls]
    v.data_langs = list(v.langs) + v.heldout
    return v


def tag_of(vocab, lang):
    """The language whose tag encodes `lang`'s words: itself, or 'und' if held out."""
    return UND if lang in vocab.heldout else lang


def read_chars(path):
    out = []
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            ch, _, _, n = line.rstrip('\n').split('\t')
            out.append((ch, int(n)))
    return out


def tones_used(pre_dir):
    """Tone indices that occur in any split of the group."""
    used = set()
    for split in os.listdir(pre_dir):
        d = os.path.join(pre_dir, split)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if not fn.endswith('.tsv'):
                continue
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                next(f)
                for line in f:
                    used.update(int(t) for t in line.rstrip('\n').rsplit('\t', 1)[1].split())
    used.discard(0)
    return sorted(used)


def build(lang_group, min_char_count=25):
    pre_dir = os.path.join(PRE, lang_group)
    with open(os.path.join(pre_dir, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    langs = sorted(meta['langs'])
    heldout = meta.get('heldout')          # None: not a fallback model; {}: nothing held out
    if heldout is not None:
        langs.append(UND)
    espeak_only = set(meta.get('espeak_only_langs', []))
    chars = read_chars(os.path.join(pre_dir, 'chars.tsv'))
    kept = sorted((c for c, n in chars if n >= min_char_count), key=ord)
    dropped = [(c, n) for c, n in chars if n < min_char_count]

    tones = tones_used(pre_dir)
    tone_vocab = meta['tone_vocab']
    output = (OUT_SPECIALS + [STRESS[1], STRESS[2], LENGTH[2], LENGTH[1]]
              + [t for t in meta['tokens'] if t not in NOT_OUTPUT]
              + [chao(tone_vocab[i]) for i in tones])
    inp = (IN_SPECIALS + [f'<src:{s}>' for s in SOURCES]
           + [f'<lang:{l}>' for l in langs] + kept)
    assert len(set(output)) == len(output) and len(set(inp)) == len(inp)
    d = {
        'lang_group': lang_group,
        'gold_fingerprint': meta['gold_fingerprint'],
        'local_tokens': meta['tokens'],
        'tone_vocab': tone_vocab,
        'langs': langs,
        'infer_source': {l: 'espeak' if l in espeak_only else 'dict' for l in langs},
        'min_char_count': min_char_count,
        'input': inp,
        'output': output,
        'dropped_chars': ''.join(c for c, _ in dropped),
    }
    if heldout is not None:
        d['heldout'] = heldout
    d['hash'] = hashlib.sha1(json.dumps([inp, output], ensure_ascii=False)
                             .encode('utf-8')).hexdigest()[:12]
    return d, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', required=True)
    ap.add_argument('--min-char-count', type=int, default=25)
    a = ap.parse_args()
    d, dropped = build(a.lang_group, a.min_char_count)
    path = os.path.join(PRE, a.lang_group, 'vocab.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    n_chars = len(d['input']) - len(IN_SPECIALS) - len(SOURCES) - len(d['langs'])
    print(f'{a.lang_group}: input {len(d["input"])} ids ({n_chars} chars, {len(d["langs"])} langs), '
          f'output {len(d["output"])} ids, hash {d["hash"]} -> {path}')
    print(f'  chars under {a.min_char_count} -> <unk>: {len(dropped)} kinds, '
          f'{sum(n for _, n in dropped):,} occurrences: {d["dropped_chars"]}')


if __name__ == '__main__':
    main()
