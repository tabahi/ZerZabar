"""Check the number words of text_normalization against the dictionaries.

    python scripts/check_normalizer.py

For every language with a dictionary, reads 0-20, 100, 1000 and a few more
numbers out with `verbalize` and looks each spoken word up in sources/base_dicts/<tag>.tsv
(lowercased). A word that is not there is not necessarily wrong (the
dictionary may lack it), but every miss should be looked at: a wrong spelling
reaches the model as a word it has never seen.
"""
import os
import sys
import unicodedata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from zerzabar import lang_codes as LC                  # noqa: E402
from zerzabar import text_normalization as TN          # noqa: E402

NUMBERS = [str(i) for i in range(21)] + ['30', '42', '100', '1000', '3,5', '3.5']


def main():
    dicts = os.path.join(REPO, 'sources', 'base_dicts')
    total_miss = 0
    for f in sorted(os.listdir(dicts)):
        if not f.endswith('.tsv'):
            continue
        tag = f[:-4]
        try:
            bcp = LC.tag_to_bcp47(tag)
        except Exception:
            continue
        with open(os.path.join(dicts, f), encoding='utf-8') as fh:
            keys = {unicodedata.normalize('NFC', line.split('\t', 1)[0].strip().lower())
                    for line in fh}
        engine = ('num2words' if TN._lookup(TN.NUM2WORDS, bcp)
                  else 'digits' if TN._lookup(TN.DIGITS, bcp) else 'none')
        words = []
        for n in NUMBERS:
            for w in TN.verbalize(n, bcp):
                if w not in words:
                    words.append(w)
        miss = [w for w in words if unicodedata.normalize('NFC', w) not in keys]
        total_miss += len(miss)
        print(f'{bcp:9} {tag:9} {engine:9} {len(words) - len(miss):3}/{len(words):<3} '
              f'missing: {" ".join(miss)}')
    print(f'{total_miss} spoken words not found in their dictionary')


if __name__ == '__main__':
    main()
