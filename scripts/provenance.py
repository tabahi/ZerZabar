"""Where each training dictionary in sources/base_dicts/ came from.

The base dictionaries are the original source here: they are CharsiuG2P's compilation, pruned for licensing. This
traces them further, to the upstream data that decides their license. For every sources/base_dicts/<tag>.tsv, counts how many of its entries (word + one
pronunciation variant, compared without spaces, slashes or stress marks) occur
in each raw source file under sources/ and in any extra directory given with
--extra (for example fresh downloads of ipa-dict; without --extra, the matches with downloads recorded in
PROVENANCE.tsv are kept). Writes sources/PROVENANCE.tsv:
one row per (tag, source) pair that explains at least --min-share of the tag's
entries, plus one 'unexplained' row per tag.

Read only: nothing in sources/base_dicts/, data/ or standard_g2p/ is changed.

    python scripts/provenance.py [--extra DIR ...] [--min-share 0.01]
"""
import argparse
import collections
import glob
import os
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRIP = str.maketrans('', '', ' /ˈˌ\'')


def norm_word(w):
    return unicodedata.normalize('NFC', w.strip().lower())


def norm_pron(p):
    return unicodedata.normalize('NFC', p.strip()).translate(STRIP)


def read_entries(path, sep=None):
    """(word, pron) pairs. Pronunciation variants split on commas, except in
    files whose separator is a comma (Britfone-style csv)."""
    out = set()
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            s = sep or ('\t' if '\t' in line else ',')
            if s not in line:
                continue
            w, p = line.split(s, 1)
            w = norm_word(w)
            variants = [p] if s == ',' else p.split(',')
            for v in variants:
                v = norm_pron(v)
                if w and v:
                    out.add((w, v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--min-share', type=float, default=0.01)
    ap.add_argument('--out', default=os.path.join(ROOT, 'sources', 'PROVENANCE.tsv'))
    a = ap.parse_args()

    recorded = collections.defaultdict(list)      # tag -> rows of earlier runs with --extra
    if not a.extra and os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            for line in f:
                t, n, src, c, share = line.rstrip('\n').split('\t')
                if src.startswith('download:'):
                    recorded[t].append((t, int(n), src, int(c), float(share)))

    cand = sorted(glob.glob(os.path.join(ROOT, 'sources', 'wikipron', '*.tsv'))
                  + glob.glob(os.path.join(ROOT, 'sources', 'espeak-ng', '*.tsv')))
    for d in a.extra:
        cand += sorted(glob.glob(os.path.join(d, '*.txt')) + glob.glob(os.path.join(d, '*.tsv'))
                       + glob.glob(os.path.join(d, '*.csv')))

    # entry -> candidate ids, built once
    names, index = [], collections.defaultdict(list)
    for i, path in enumerate(cand):
        # A file from --extra is named by its basename: the directory is a local download.
        names.append(os.path.relpath(path, ROOT) if path.startswith(ROOT)
                     else 'download:' + os.path.basename(path))
        for e in read_entries(path):
            index[e].append(i)
    print('candidates: %d   distinct entries: %d' % (len(cand), len(index)))

    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, 'sources', 'base_dicts', '*.tsv'))):
        tag = os.path.basename(path)[:-4]
        by_word = collections.defaultdict(set)
        for w, p in read_entries(path, sep='\t'):
            by_word[w].add(p)
        n = len(by_word)
        hits = collections.Counter()      # words with at least one variant found
        unexplained = 0
        for w, prons in by_word.items():
            found = set()
            for p in prons:
                found.update(index.get((w, p), ()))
            hits.update(found)
            if not found:
                unexplained += 1
        for i, c in hits.most_common():
            if c / n >= a.min_share:
                rows.append((tag, n, names[i], c, c / n))
        rows.extend(recorded[tag])
        rows.append((tag, n, 'unexplained', unexplained, unexplained / n))
        print('%-10s %7d words  top: %s  unexplained %.1f%%' % (
            tag, n, ', '.join('%s %.0f%%' % (os.path.basename(names[i]), 100 * c / n)
                              for i, c in hits.most_common(2)), 100 * unexplained / n))

    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('tag\tn_words\tsource\twords_found\tshare\n')
        for tag, n, src, c, share in rows:
            f.write('%s\t%d\t%s\t%d\t%.4f\n' % (tag, n, src, c, share))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
