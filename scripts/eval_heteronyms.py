"""Score the heteronym readings on tests/data/heteronyms_<lang>.txt (hand-written sentences, the right reading marked).

    python scripts/eval_heteronyms.py [--lang fr] [--model PATH] [--auto [--lm FILE.gguf]] [--show N] [--min ACC]

Each line is `word | sense | sentence` with the target in [brackets]. A sense is a column of mappings/heteronyms.tsv (noun,
verb, past) or one defined in the file's `#@ word sense ipa` lines. The sentence is split and read as phonemize_words reads
it; the target's IPA is compared with the sense's. Two readings are scored: `first`, the dictionary's first variant (what
every word got before 0.1.2: rules=False), and `now`: the default reading, or with --auto the language model's. Exit status 1 if `now` is below --min.
"""
import argparse
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, 'tests', 'data', 'heteronyms_{}.txt')


def load(path=DATA.format('en')):
    """-> (extra senses {(word, sense): ipa}, items [(line no, word, sense, before, target, after)])."""
    extra, items = {}, []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip('\n')
            if line.startswith('#@'):
                _, word, sense, ipa = line.split(None, 3)
                extra[word, sense] = ipa.strip()
            elif line.strip() and not line.startswith('#'):
                word, sense, sent = [x.strip() for x in line.split('|', 2)]
                a, rest = sent.split('[', 1)
                target, b = rest.split(']', 1)
                items.append((n, word, sense, a, target, b))
    return extra, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lang', default='en')
    ap.add_argument('--model', default=None, help='models folder (default: as G2P())')
    ap.add_argument('--show', type=int, default=40, help='failures to list')
    ap.add_argument('--min', type=float, default=0.0, help='fail below this accuracy of `now`')
    ap.add_argument('--auto', action='store_true', help='score heteronyms_auto (needs llama-cpp-python)')
    ap.add_argument('--lm', help='the GGUF file to use (default: downloaded)')
    a = ap.parse_args()
    import zerzabar
    g = zerzabar.G2P(a.model, heteronyms_auto=a.auto, heteronyms_warn=False, heteronyms_model=a.lm)
    lang = a.lang
    extra, items = load(DATA.format(lang))
    table = g.heteronyms.table[lang]
    m = g.model(lang)
    stats = defaultdict(lambda: [0, 0, 0])               # word -> n, first right, now right
    fails, bad = [], 0
    for n, word, sense, before, target, after in items:
        want = extra.get((word, sense)) or table.get(word, {}).get(sense)
        if want is None:
            print(f'line {n}: no reading for {word} / {sense}')
            bad += 1
            continue
        if want not in [m.vocab.to_ipa(v) for v in (m.lexicon.get(word, lang) or [])] and g.heteronyms.ids(m, lang, word, want) is None:
            print(f'line {n}: {want} is neither a lexicon variant nor encodable')
            bad += 1
            continue
        words = g.split(before + target + after, lang)
        idx = len(g.split(before, lang)) if before.strip() else 0
        assert words[idx].lower() == target.lower(), (n, words, idx)
        first = g.phonemize_words(words, lang, rules=False).ipa[idx]
        r = g.phonemize_words(words, lang)
        now = r.ipa[idx]
        s = stats[word + ' ' + sense]
        s[0] += 1
        s[1] += first == want
        s[2] += now == want
        if now != want:
            fails.append((n, word, sense, want, now, (before + '[' + target + ']' + after).strip()))
    n = sum(s[0] for s in stats.values())
    first = sum(s[1] for s in stats.values())
    now = sum(s[2] for s in stats.values())
    print(f'{n} sentences   first variant {first / n:.1%}   now {now / n:.1%}\n')
    per_word = defaultdict(lambda: [0, 0, 0])
    for k, s in stats.items():
        for i in range(3):
            per_word[k.split()[0]][i] += s[i]
    print('word             n   first   now')
    for w, s in sorted(per_word.items(), key=lambda kv: (kv[1][2] - kv[1][0], kv[0])):
        if s[2] < s[0]:
            print(f'{w:14} {s[0]:4} {s[1]:6} {s[2]:6}')
    print(f'\n{len(fails)} failures' + (f' (first {a.show})' if len(fails) > a.show else '') + ':')
    for n_, w, sense, want, got, sent in fails[:a.show]:
        print(f'  {n_:4} {w}/{sense}: want {want}, got {got}   {sent}')
    sys.exit(1 if bad or now / n < a.min else 0)


if __name__ == '__main__':
    main()
