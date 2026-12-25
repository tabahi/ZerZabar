"""Build zerzabar/mappings/broken_words.tsv: words that texts often write in pieces, one of them a heteronym (Urdu ملا قات for ملاقات).

    python scripts/build_broken_words.py

A run of two or three pieces is listed when the dictionary has the joined word and the Leipzig corpora (CC BY 4.0, NOTICE.md)
write it joined at least RATIO times as often as in pieces. SKIP: read by eye, often two
words after all (یا سر "or the head"), or a joined form that is itself two words.
"""
import glob
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
OUT = os.path.join(ROOT, 'zerzabar', 'mappings', 'broken_words.tsv')
LANGS = ['ur']
RATIO, TIMES = 15, 3
SKIP = {'ur': set('''کیا او ر|کا دور ہ|نو کیا|کی بل|ٹی بل|دو سر|سر و|پیر و|سر ا|پیر ا|بن یا|دور ا|علم ا|بنا دی ا|ا ظہار کیا|ا دا کیا|بنا د یا|او ر ملک|رہا ہو ں|کا روبار ہوا|کااظہا ر کیا|کیا جا تاہے|ہوا او ر|رہا ئش گاہ|غیر سر کاری|پر سن|یا سر|ک سر|ملا نے|ملا زمان|طا لب علم'''.split('|'))}


def main():
    import zerzabar
    from train_heteronyms import CORPORA, LEIPZIG
    g, rows = zerzabar.G2P(device='cpu', heteronyms_warn=False), []
    for lang in LANGS:
        table, has = g.heteronyms.table[lang], g.model(lang).lexicon.get
        words, runs = Counter(), Counter()
        for path in sorted(p for c in CORPORA[lang] for p in glob.glob(os.path.join(LEIPZIG, c, '*sentences.txt'))):
            for line in open(path, encoding='utf-8'):
                for part in re.split(r'[^\w\s]', line.rstrip('\n').split('\t')[-1]):      # no word runs over punctuation
                    ws = part.split()
                    words.update(ws)
                    for i, w in enumerate(ws):
                        if w in table:
                            runs.update({tuple(ws[a:a + n]) for n in (2, 3) for a in range(max(0, i - n + 1), i + 1) if a + n <= len(ws)})
        for run, n in sorted(runs.items()):
            whole = ''.join(run)
            if n >= TIMES and words[whole] >= RATIO * n and ' '.join(run) not in SKIP[lang] and has(whole, lang):
                rows.append((lang, ' '.join(run), whole, n, words[whole]))
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('# Words often written in pieces: lang, the pieces, the word. Built by scripts/build_broken_words.py from Leipzig corpora (CC BY 4.0).\n')
        f.writelines(f'{lang}\t{pieces}\t{whole}\n' for lang, pieces, whole, _, _ in rows)
    for r in sorted(rows, key=lambda r: -r[3]):
        print(*r[1:])


if __name__ == '__main__':
    main()
