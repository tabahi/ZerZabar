"""Learn zerzabar/mappings/align_<lang>.json (zerzabar/align.py) from a model file's dictionary, and score it.

    python scripts/build_alignment.py [--model MODEL.pt] [--lang en] [--score-only] [--max-words N] [--dict FILE]

The score is against tests/data/alignment_<lang>.txt (hand-written alignments): the share of letters given a right
sound, among the letters that have one, for all letters and for vowel letters, and the share of words with every
such letter right. Settings are chosen on the odd-numbered words (dev); report the even-numbered ones (test).
"""
import argparse
import json
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zerzabar import align as A                  # noqa: E402

VOWEL_LETTERS = set('aeiouyœæаеёиоуыэюя')      # Arabic script writes few vowels: no vowel score there
MODELS = os.path.join(ROOT, 'tmp', 'checkpoints')


def load_gold(path, usual=()):
    """-> [(word, phonemes, [set of sound indices per letter])]."""
    usual = dict(usual)                      # a bare letter's sound, when it is not the letter itself
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            word, rest = [x.strip() for x in line.split('|')]
            ph, letters, spelled = [], [], ''
            for t in rest.split():
                chunk, sounds = t.split('=', 1) if '=' in t else (t, usual.get(t, t))
                sounds = [] if sounds == '_' else sounds.split('.')
                idx = set(range(len(ph), len(ph) + len(sounds)))
                ph += sounds
                letters += [idx] * len(chunk)
                spelled += chunk
            assert spelled == word, (word, spelled)
            out.append((word, ph, letters))
    return out


def score(aligner, gold, show=0):
    n = right = nv = rv = words = 0
    for word, ph, want in gold:
        got = aligner.align(word, ph) or [[] for _ in word]
        ok = True
        for ch, w, g in zip(word, want, got):
            if not w:
                continue
            hit = bool(g) and g[0] in w
            n, right = n + 1, right + hit
            if unicodedata.normalize('NFD', ch)[0] in VOWEL_LETTERS:
                nv, rv = nv + 1, rv + hit
            ok &= hit
        words += ok
        if not ok and show > 0:
            show -= 1
            print('  ', word, ' '.join(f'{c}:{".".join(ph[i] for i in g) or "_"}' for c, g in zip(word, got)))
    vowels = f'   vowel letters {rv / nv:.1%} ({rv}/{nv})' if nv else ''
    return f'letters {right / n:.1%} ({right}/{n}){vowels}   whole words {words / len(gold):.1%} of {len(gold)}'


def sample(words, n):
    """At most n of `words`, evenly spread."""
    step = max(1.0, len(words) / n)
    return [words[int(i * step)] for i in range(int(len(words) / step))]


def read_dict(path, lang, n):
    """A WikiPron-style file -> [(word, phonemes)], in the model's tokens (the first pronunciation of each word)."""
    from zerzabar import lang_codes as LC
    from zerzabar.pins import PinError, ipa_to_label
    with open(path, encoding='utf-8') as f:
        rows = {}
        for line in f:
            word, _, ipa = line.rstrip('\n').partition('\t')
            if ipa and all(unicodedata.category(c)[0] in 'LM' for c in word):
                rows.setdefault(word, ipa.split(',')[0].strip().strip('/'))
    pairs, bad = [], 0
    for word in sample(sorted(rows), n):
        try:
            pairs.append((word, ipa_to_label(rows[word], lang, LC.lang_group(lang))[0]))
        except PinError:
            bad += 1
    print(f'{path}: {len(rows)} words, {len(pairs)} taken, {bad} with a sound the model has no token for')
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', help='default: the model G2P would use for the language')
    ap.add_argument('--lang', default='en')
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--show', type=int, default=0, help='wrong dev words to list')
    ap.add_argument('--max-words', type=int, default=120_000, help='train on an even sample of this many words')
    ap.add_argument('--dict', help='train on this WikiPron-style file (word<TAB>/ipa/, ...) instead of the lexicon')
    a = ap.parse_args()
    path = os.path.join(A.MAPPINGS, f'align_{a.lang}.json')
    if not a.score_only:
        if a.dict:
            pairs = read_dict(a.dict, a.lang, a.max_words)
        else:
            from zerzabar.group_model import GroupModel
            model = a.model
            if not model:
                from zerzabar.models import Registry
                model = Registry(MODELS).model_for(a.lang)[1]
            m = GroupModel.load(model)
            words = [w for w in sorted(m.lexicon.words(a.lang)) if all(unicodedata.category(c)[0] in 'LM' for c in w)]
            words = sample(words, a.max_words)
            pairs = [(w, m.vocab.decode_target(m.lexicon.get(w, a.lang)[0])[0]) for w in words]
        more = A.MORE_CHUNKS.get(a.lang.split('-')[0], ())
        table = A.train(pairs, log=print, more=more,
                        vowels_follow=a.lang.split('-')[0] in ('ar', 'ur'))
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'format': A.FORMAT, 'words': len(pairs), 'more': list(more), 'chunks': table}, f, ensure_ascii=False,
                      separators=(',', ':'), sort_keys=True)
        print(f'{len(pairs)} words, {len(table)} chunks -> {path}')
    gold_path = os.path.join(ROOT, 'tests', 'data', f'alignment_{a.lang}.txt')
    if not os.path.exists(gold_path):
        return
    gold = load_gold(gold_path, {'g': 'ɡ', 'r': 'ɹ', 'l': 'ɫ'} if a.lang == 'en' else ())
    al = A.Aligner.load(a.lang)
    print('dev ', score(al, gold[1::2], a.show))
    print('test', score(al, gold[0::2]))


if __name__ == '__main__':
    main()
