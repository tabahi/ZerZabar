"""CharsiuG2P baseline on the preprocessed splits, scored on local tokens.

    python training/eval/baseline_charsiu.py --lang-group latin --splits valid test
    python training/eval/baseline_charsiu.py --lang-group latin --langs pt-BR   # rerun one, re-score the rest

Runs the CharsiuG2P model (goldG2P, the settings BFA uses: greedy, max_length
64) on every word of tmp/preprocessed/<lang_group>/<split>/, labels its IPA
with the same path as the training data (prepare_dicts.label), and compares
with the dictionary variants. Writes to tmp/baseline/<lang_group>/:

    <split>/<bcp47>.tsv   word, predicted IPA, predicted tokens, correct flags
    report.md             per-language and total metrics

Metrics (a word is right if it matches ANY dictionary variant):
    wa_ph       word accuracy, tokens only
    wa_ph_st    word accuracy, tokens and stress
    wa_all      word accuracy, tokens, stress and length
    per         phone error rate on tokens: edit distance to the closest
                variant, summed, over the summed length of those variants
    unk         words whose prediction has a token outside the list (<unk>)

Languages merged from two CharsiuG2P tags (is = ice + isl, sk = slk + slo) are
run with the first tag only.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'training', 'preprocessing'))

import json                                                     # noqa: E402
from label_rules import fix_ipa                                 # noqa: E402
from prepare_dicts import label                                 # noqa: E402


def read_split(path):
    """-> {word: [(ph, st, ln), ...]} in file order."""
    words = defaultdict(list)
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            w, ph, st, ln, _ = line.rstrip('\n').split('\t')
            words[w].append((ph.split(' '), [int(x) for x in st.split(' ')],
                             [int(x) for x in ln.split(' ')]))
    return words


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(pred, variants):
    """pred = (ph, st, ln) or None -> dict of per-word results."""
    if pred is None:
        ref = min(len(v[0]) for v in variants)
        return dict(ph=0, ph_st=0, all=0, edits=ref, ref_len=ref, unk=0)
    ph, st, ln = pred
    ok_ph = any(ph == v[0] for v in variants)
    ok_st = any(ph == v[0] and st == v[1] for v in variants)
    ok_all = any((ph, st, ln) == (v[0], v[1], v[2]) for v in variants)
    best = min(((edit_distance(ph, v[0]), len(v[0])) for v in variants),
               key=lambda x: x[0] / max(x[1], 1))
    return dict(ph=int(ok_ph), ph_st=int(ok_st), all=int(ok_all),
                edits=best[0], ref_len=best[1], unk=int('<unk>' in ph))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', default='latin')
    ap.add_argument('--splits', nargs='+', default=['valid', 'test'])
    ap.add_argument('--data', default=os.path.join(REPO, 'tmp', 'preprocessed'))
    ap.add_argument('--out', default=os.path.join(REPO, 'tmp', 'baseline'))
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--langs', nargs='+', default=None,
                    help='run CharsiuG2P on these languages only; the others are re-scored from their '
                         'saved predictions (<out>/<group>/<split>/<lang>.tsv) against the current references')
    args = ap.parse_args()

    from training.eval.charsiu_g2p import goldG2P
    G = goldG2P(device=args.device)
    lg = args.lang_group
    src = os.path.join(args.data, lg)
    meta = json.load(open(os.path.join(src, 'meta.json'), encoding='utf-8'))
    out_dir = os.path.join(args.out, lg)
    results = {}                               # (split, bcp) -> totals

    for split in args.splits:
        os.makedirs(os.path.join(out_dir, split), exist_ok=True)
        for bcp in sorted(meta['langs']):
            path = os.path.join(src, split, bcp + '.tsv')
            if not os.path.exists(path) or not meta['langs'][bcp]:
                continue                      # no CharsiuG2P tag (ps, model-only)
            tag = meta['langs'][bcp][0]
            words = read_split(path)
            wl = list(words)
            t0 = time.time()
            saved = os.path.join(out_dir, split, bcp + '.tsv')
            if args.langs is not None and bcp not in args.langs and os.path.exists(saved):
                with open(saved, encoding='utf-8') as f:
                    prev = dict(line.rstrip('\n').split('\t')[:2] for line in list(f)[1:])
                if all(w in prev for w in wl):
                    ipas = [prev[w] if prev[w] != 'None' else None for w in wl]
                else:
                    ipas = G._generate(wl, tag)
            else:
                ipas = G._generate(wl, tag)
            tot = defaultdict(int)
            with open(os.path.join(out_dir, split, bcp + '.tsv'), 'w', encoding='utf-8') as f:
                f.write('word\tipa\tph\tstress\tlength\tok_ph\tok_ph_st\tok_all\tedits\n')
                for w, ipa in zip(wl, ipas):
                    lab, _ = label(fix_ipa(w, ipa or '', tag), tag, lg, keep_unk=True)   # the references went through it too
                    pred = None if lab is None else lab[:3]
                    r = score(pred, words[w])
                    for k, v in r.items():
                        tot[k] += v
                    tot['n'] += 1
                    tot['truncated'] += int(len((ipa or '').encode('utf-8')) >= 60)
                    f.write('%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\n' % (
                        w, ipa, *(' '.join(map(str, x)) for x in (pred or ([], [], []))),
                        r['ph'], r['ph_st'], r['all'], r['edits']))
            results[(split, bcp)] = tot
            print(f'{split} {bcp:7} n={tot["n"]:5} wa_ph={100 * tot["ph"] / tot["n"]:5.1f} '
                  f'wa_ph_st={100 * tot["ph_st"] / tot["n"]:5.1f} '
                  f'per={100 * tot["edits"] / max(tot["ref_len"], 1):5.2f} '
                  f'({time.time() - t0:.0f}s)', flush=True)

    write_report(os.path.join(out_dir, 'report.md'), lg, args.splits, meta, results)


def write_report(path, lg, splits, meta, results, title='CharsiuG2P baseline'):
    def row(name, t):
        n = max(t['n'], 1)
        return (f'| {name} | {t["n"]:,} | {100 * t["ph"] / n:.1f} | {100 * t["ph_st"] / n:.1f} | '
                f'{100 * t["all"] / n:.1f} | {100 * t["edits"] / max(t["ref_len"], 1):.2f} | '
                f'{t["unk"]:,} | {t["truncated"]:,} |')

    lines = [f'# {title}, `{lg}`', '',
             'Scored on local tokens; a word is right if it '
             'matches any dictionary variant. `trunc` = output of 60+ bytes, near the max_length 64 cut.', '']
    for split in splits:
        keys = [k for k in results if k[0] == split]
        if not keys:
            continue
        total = defaultdict(int)
        for k in keys:
            for m, v in results[k].items():
                total[m] += v
        macro = {m: sum(results[k][m] / max(results[k]['n'], 1) for k in keys) / len(keys)
                 for m in ('ph', 'ph_st', 'all')}
        lines += [f'## {split}', '',
                  f'Macro average over {len(keys)} languages: wa_ph {100 * macro["ph"]:.1f}, '
                  f'wa_ph_st {100 * macro["ph_st"]:.1f}, wa_all {100 * macro["all"]:.1f}.', '',
                  '| lang | words | wa_ph % | wa_ph_st % | wa_all % | PER % | unk | trunc |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k in sorted(keys, key=lambda k: results[k]['ph'] / max(results[k]['n'], 1)):
            lines.append(row(k[1], results[k]))
        lines += [row('**all (micro)**', total), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
