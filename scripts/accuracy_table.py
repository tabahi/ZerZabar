"""Write docs/ACCURACY.md: test-set word accuracy of the shipped models, per language,
from the training reports (tmp/runs/<model>/report_test.md) of the models in the
manifest (zerzabar.models.scan): a language's fine-tune where it has one.

    python scripts/accuracy_table.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from zerzabar.models import default_dir, scan   # noqa: E402

NAMES = {}


def report(name):
    rows = {}
    with open(os.path.join(ROOT, 'tmp', 'runs', name, 'report_test.md'), encoding='utf-8') as f:
        lines = f.read().splitlines()
    head = next(l for l in lines if l.startswith('| lang |'))
    cols = [c.strip() for c in head.strip('|').split('|')]
    for l in lines:
        c = [x.strip() for x in l.strip('|').split('|')]
        if len(c) == len(cols) and re.fullmatch(r'[a-zA-Z-]+', c[0]) and c[0] != 'lang':
            rows[c[0]] = dict(zip(cols, c))
    return rows


def main():
    m = scan(default_dir())
    out = ['# Accuracy of the shipped models', '',
           'Test set of each language (the CharsiuG2P split; up to 500 words), network only: the dictionary lookup',
           'is off, since every test word is in the shipped lexicon. A word counts as right if it matches any of its',
           'dictionary variants. **sounds**: the phonemes; **full**: phonemes, stress, length and tone.',
           '**CharsiuG2P**: a multilingual ByT5 G2P model, scored on sounds on the same words and labels.',
           '', 'Group `fallback`: the languages only the fallback model reads, tested on held-out words of their own WikiPron',
           'dictionaries. Most of these tests are small: with 25 words, one word is 4 points.',
           'Written by `scripts/accuracy_table.py` from the training reports.', '',
           '| group | lang | words | sounds | full | CharsiuG2P | model |', '|---|---|---:|---:|---:|---:|---|']
    for group, g in sorted(m['groups'].items()):
        cache = {}
        for lang in g['langs']:
            rel = g['finetunes'].get(lang, g['default'])
            name = os.path.splitext(os.path.basename(rel))[0]
            if name not in cache:
                cache[name] = report(name)
            r = cache[name].get(lang)
            if not r:
                continue
            base = r.get('CharsiuG2P wa_ph', '')
            out.append(f'| {group} | {lang} | {r["words"]} | {r["ar wa_ph"]} | {r["ar wa_all"]} | '
                       f'{base if base not in ("", "–") else "–"} | `{name}` |')
    fb = m['fallback']
    if fb:
        name = os.path.splitext(os.path.basename(fb['model']))[0]
        rep = report(name)
        for lang in fb['langs']:
            r = rep.get(lang)
            if r:
                out.append(f'| fallback | {lang} | {r["words"]} | {r["ar wa_ph"]} | {r["ar wa_all"]} | – | `{name}` |')
    path = os.path.join(ROOT, 'docs', 'ACCURACY.md')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    print('wrote', path, sum(l.startswith('| ') for l in out) - 1, 'languages')


if __name__ == '__main__':
    main()
