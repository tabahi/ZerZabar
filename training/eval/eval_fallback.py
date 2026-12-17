"""Score the fallback model on what it is for: new languages and languages it never saw.

    python training/eval/eval_fallback.py tmp/fallback_checkpoints/v001_fallback_a.pt [--device cuda] [--out FILE.md]

Network only, greedy decoder, test split (metrics: training/metrics.py). Three parts:

1. Held-out test languages (prepare_fallback.HELDOUT), read with <lang:und>. 'novel' = only the words
   whose spelling is in no training language (loanwords and cognates make the rest easier). Beside it
   the baseline a user has without a fallback: the group models, each word list read as if it were
   one of the group's languages. `best` is the language with the lowest PER, picked on the same words, so
   this baseline is flattered; `median` is the median language, what a blind pick gives.
2. New languages (WikiPron, trained on): with their own tag, and with <lang:und>.
3. Languages that have a group model: own tag and <lang:und> (information only).

Parts 2 and 3 pool words (micro) and average languages (macro).
"""
import argparse
import json
import os
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from training.data.vocab import PRE, UND                           # noqa: E402
from training.metrics import Tally, edit_distance, has_repeat      # noqa: E402
from zerzabar.group_model import GroupModel                        # noqa: E402
from zerzabar.models import Registry                               # noqa: E402

DATA = os.path.join(PRE, 'fallback')
# script -> the group model to compare with; Hebrew has none
SCRIPT_GROUP = {'LATIN': 'latin', 'CYRILLIC': 'cyrillic', 'ARABIC': 'abjad', 'DEVANAGARI': 'brahmic',
                'THAI': 'thai_khmer'}


def read(split, lang):
    """-> {word: [(ph, stress, length, tone), ...]}"""
    out = defaultdict(list)
    with open(os.path.join(DATA, split, lang + '.tsv'), encoding='utf-8') as f:
        next(f)
        for line in f:
            w, ph, *rest = line.rstrip('\n').split('\t')
            out[w].append((ph.split(), *([int(x) for x in c.split()] for c in rest)))
    return out


def counts(p, refs):
    """training.metrics.score, on labels instead of ids (models differ in vocabulary)."""
    al = any(tuple(p) == r for r in refs)
    d, rl = min((edit_distance(p[0], r[0]), len(r[0])) for r in refs)
    rep = any(has_repeat(r[0]) for r in refs)
    return {'n': 1, 'ph': int(any(p[0] == r[0] for r in refs)),
            'ph_st': int(any(tuple(p[:2]) == r[:2] for r in refs)), 'all': int(al),
            'edits': d, 'ref_len': rl, 'rep_n': int(rep), 'rep_all': int(rep and al)}


def run(m, words, tag):
    """{word: label} of the network alone, words encoded with `tag`."""
    out = m._network(sorted(words), tag, 'ar', 1024)
    return {w: m.vocab.decode_target(ids) for w, ids in out.items()}


def tally(refs, pred, lang, t, only=None):
    for w, r in refs.items():
        if only is None or w in only:
            t.add(lang, counts(pred[w], r))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('model')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out')
    a = ap.parse_args()
    fb = GroupModel.load(a.model, a.device)
    held = fb.vocab.d['heldout'].get('test')
    if not held:
        sys.exit(f'{a.model} was trained with no language held out: nothing unseen to score')
    files = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, 'test')))
    with open(os.path.join(DATA, 'meta.json'), encoding='utf-8') as f:
        new = set(json.load(f)['new_langs'])
    seen = set()
    for s in ('train', 'espeak'):
        for f in os.listdir(os.path.join(DATA, s)):
            seen.update(read(s, f[:-4]))

    refs = {l: read('test', l) for l in held}
    ours, novel = Tally(), Tally()
    for l in held:
        pred = run(fb, refs[l], UND)
        tally(refs[l], pred, l, ours)
        tally(refs[l], pred, l, novel, {w for w in refs[l] if w not in seen})
    # group models: the group of the words' script
    reg = Registry()
    models = {g: GroupModel.load(os.path.join(reg.dir, r['default']), a.device)
              for g, r in reg.manifest['groups'].items() if g in SCRIPT_GROUP.values()}
    base = {}
    for l in held:
        script = Counter(unicodedata.name(c, '?').split(' ')[0] for w in refs[l] for c in w if c.isalpha())
        g = SCRIPT_GROUP.get(script.most_common(1)[0][0])
        if not g:
            base[l] = (g, None)
            continue
        m = models[g]
        rows = []
        for tag in m.langs:
            t = Tally()
            tally(refs[l], run(m, refs[l], tag), l, t)
            rows.append((t.micro()['per'], t.micro()['wa_ph'], tag))
        rows.sort()
        base[l] = (g, (rows[0], statistics.median(r[0] for r in rows), statistics.median(r[1] for r in rows)))

    L = [f'# {fb.extra.get("name", a.model)}: new and unseen languages', '',
         'Network only, test split. Written by `training/eval/eval_fallback.py`, which explains the columns.', '',
         '## Languages never trained on', '',
         '| lang | words | PER | wa_ph | wa_all | novel words | novel PER | novel wa_ph | group model | best tag: PER / wa_ph '
         '| median tag: PER / wa_ph |', '|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    for l in held:
        r, n = ours.per_lang()[l], novel.per_lang().get(l)
        g, b = base[l]
        L.append(f'| {l} | {r["n"]} | {r["per"]:.1f} | {r["wa_ph"]:.1f} | {r["wa_all"]:.1f} | '
                 + (f'{n["n"]} | {n["per"]:.1f} | {n["wa_ph"]:.1f} | ' if n else '0 | – | – | ')
                 + (f'{g} | {b[0][2]}: {b[0][0]:.1f} / {b[0][1]:.1f} | {b[1]:.1f} / {b[2]:.1f} |' if b
                    else 'none | – | – |'))
    o, n = ours.macro(), novel.macro()
    L.append(f'| **macro** | | {o["per"]:.1f} | {o["wa_ph"]:.1f} | {o["wa_all"]:.1f} | | {n["per"]:.1f} | {n["wa_ph"]:.1f} | | | |')
    cmp_ = [l for l in held if base[l][1]]
    mean = lambda xs: sum(xs) / len(xs)                            # noqa: E731
    pl = ours.per_lang()
    L.append(f'| **macro, the {len(cmp_)} with a group model** | | {mean([pl[l]["per"] for l in cmp_]):.1f} | '
             f'{mean([pl[l]["wa_ph"] for l in cmp_]):.1f} | {mean([pl[l]["wa_all"] for l in cmp_]):.1f} | | | | | '
             f'{mean([base[l][1][0][0] for l in cmp_]):.1f} / {mean([base[l][1][0][1] for l in cmp_]):.1f} | '
             f'{mean([base[l][1][1] for l in cmp_]):.1f} / {mean([base[l][1][2] for l in cmp_]):.1f} |')

    per_new = None
    for title, langs in (('New languages (WikiPron)', [l for l in files if l in new]),
                         ('Languages with a group model', [l for l in files if l not in new and l not in held])):
        own, und = Tally(), Tally()
        for l in langs:
            r = read('test', l)
            tally(r, run(fb, r, l), l, own)
            tally(r, run(fb, r, UND), l, und)
        L += ['', f'## {title}', '', f'{len(langs)} languages, {own.micro()["n"]:,} words.', '',
              '| tag | micro PER | micro wa_ph | micro wa_all | macro PER | macro wa_ph | macro wa_all |',
              '|---|---:|---:|---:|---:|---:|---:|']
        for name, t in (('own', own), ('und', und)):
            x, y = t.micro(), t.macro()
            L.append(f'| {name} | ' + ' | '.join(f'{v[k]:.1f}' for v in (x, y) for k in ('per', 'wa_ph', 'wa_all')) + ' |')
        if per_new is None:
            per_new = (own.per_lang(), und.per_lang())
    L += ['', '### Per new language', '', '| lang | test words | PER | wa_ph | wa_all | und PER | und wa_ph |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for l, r in sorted(per_new[0].items(), key=lambda kv: -kv[1]['n']):
        u = per_new[1][l]
        L.append(f'| {l} | {r["n"]} | {r["per"]:.1f} | {r["wa_ph"]:.1f} | {r["wa_all"]:.1f} | {u["per"]:.1f} | {u["wa_ph"]:.1f} |')
    text = '\n'.join(L) + '\n'
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text)
    print(text)


if __name__ == '__main__':
    main()
