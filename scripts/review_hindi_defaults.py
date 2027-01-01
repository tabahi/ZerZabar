"""The words whose present reading Hindi contradicts, for a native reader to check: tmp/heteronyms/hindi/review_defaults.tsv.

    python scripts/review_hindi_defaults.py            # write the sheet, the most frequent first; put y or n in its first column
    python scripts/review_hindi_defaults.py --apply    # the rows marked y -> sources/own_readings.tsv
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_hindi_readings import OUT, ROOT
SHEET = os.path.join(os.path.dirname(OUT), 'review_defaults.tsv')
OWN = os.path.join(ROOT, 'sources', 'own_readings.tsv')


def differ(a, b):
    pairs = {frozenset(x) for x in zip(a, b) if x[0] != x[1]}
    if pairs <= {frozenset('EY'), frozenset('IY')}:
        return 'ai'                                 # پیدا: ai, not e
    if pairs <= {frozenset('OW'), frozenset('UW')}:
        return 'au'                                 # موت
    return 'long' if all(x <= set('IEYUOW') for x in pairs) else 'short'


def main():
    own = {tuple(l.split('\t')[:2]) for l in open(OWN, encoding='utf-8')}
    if '--apply' in sys.argv:
        rows = [l.rstrip('\n').split('\t') for l in open(SHEET, encoding='utf-8') if l.lower().startswith('y\t')]
        new = [f'ur\t{r[1]}\t{r[4]}\n' for r in rows if ('ur', r[1]) not in own]
        with open(OWN, 'a', encoding='utf-8') as f:
            f.write('# ur, from Hindi spelling (scripts/review_hindi_defaults.py), chosen by Claude, not checked by ear. To undo one: delete its line, then python -m training.lexicon on the abjad model\n')
            f.writelines(new)
        print(len(new), 'readings added to', OWN)
        return
    if os.path.exists(SHEET) and any(l[0] in 'ynYN' for l in open(SHEET, encoding='utf-8')):
        sys.exit(f'{SHEET} has marks in it: move it away first')
    d, out = json.load(open(OUT)), []
    for w, e in d.items():
        rs = e['readings']
        n = sum(r['n'] for r in rs)
        if any(r['now'] for r in rs) or n < 20 or rs[0]['n'] < .8 * n or ('ur', w) in own:
            continue
        out.append((e['count'], w, e['ipa'], rs[0]['ipa'], (rs[0]['hindi'] or ['-'])[0], differ(e['key'], rs[0]['key']), round(rs[0]['n'])))
    out.sort(reverse=True)
    with open(SHEET, 'w', encoding='utf-8') as f:
        f.write('mark\tword\tin Urdu text\tnow\tproposed\tHindi\tkind\tin Hindi text\n')
        f.writelines('\t'.join(['', w, str(c), now, new, h, k, str(n)]) + '\n' for c, w, now, new, h, k, n in out)
    from collections import Counter
    tot = 28086131
    print(len(out), 'words', f'{sum(x[0] for x in out) / tot:.2%} of Urdu text', Counter(x[5] for x in out),
          f'the first 300: {sum(x[0] for x in out[:300]) / tot:.2%}')
    for x in out[:50] + out[300:330]:
        print(*x)


if __name__ == '__main__':
    main()
