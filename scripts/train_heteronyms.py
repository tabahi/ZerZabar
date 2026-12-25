"""Train zerzabar/mappings/heteronyms_auto.npz: the classifiers of heteronyms_auto (zerzabar/readings.py).

    python scripts/train_heteronyms.py collect                      # sentences of the Leipzig corpora with a heteronym
    python scripts/train_heteronyms.py label --shard 0/2 --lm FILE.gguf      # their readings, by Qwen3.5-4B (heteronym_teacher.py)
    ... collect --langs en --more read; ... label --langs en --more read --shard 0/2 --lm FILE.gguf        # more of a frequent word
    python scripts/train_heteronyms.py vectors --langs en           # the small model's vectors of them, and of the test sets
    python scripts/train_heteronyms.py train                        # the classifiers, and their scores

Stages 2 and 3 want a GPU and can run one process per shard / language; train takes a minute on the CPU. The files in
between are in tmp/heteronyms/auto/. Sentences of the test sets are never trained on.

Words whose readings are the same two grammatical forms share a classifier (GROUPS), which also covers the rare ones; any word
may have its own. Which of the two, or neither (the default reading), is decided on held-out sentences (5-fold).
"""
import argparse
import glob
import json
import multiprocessing
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
WORK = os.path.join(ROOT, 'tmp', 'heteronyms', 'auto')
LEIPZIG = os.path.join(ROOT, 'tmp', 'leipzig')
# licensed CC BY 4.0 (NOTICE.md)
CORPORA = {'en': ['eng_news_2025_1M'], 'fr': ['fra_news_2024_1M'], 'ru': ['rus_news_2024_1M'],
           'ur': ['urd_newscrawl_2016_1M', 'urd_news_2020_30K', 'urd-in_web_2015_100K'],
           'zh': ['zho_news_2020_300K'], 'zh-Hant': ['cmn-tw_web_2020_300K']}
PER_WORD, PER_PAIR_FORM = 600, 120                  # sentences per word; per form of an English noun / verb pair
# the vectors: a model of the Hub at a fixed revision, how many layers of it, and how often it is given the sentence
SMALL = {'model': 'Qwen/Qwen3-0.6B', 'revision': 'c1899de289a04d12100db370d81485cdf75e47ca', 'layer': 18, 'copies': 2}
LARGE = {**SMALL, 'model': 'Qwen/Qwen3-1.7B', 'revision': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}
ENCODERS = {'ur': LARGE, 'ru': LARGE}               # the others: SMALL. LARGE is no better in English, French and Mandarin, better in Russian, much in Urdu
# the share of each reading in text, where the random rows cannot tell: the sentences the rules leave unlabelled are often questions
SHARES = {('ur', 'کیا'): (0.9, 0.1)}
CUES_FIRST = {'ru'}                                 # labels of the shared classifier's words that no cue settles: kept if a classifier of the cues agrees
GROUPS = {'en': [('noun', 'verb')], 'fr': [('noun', 'verb')], 'ru': [('sg', 'pl')]}
EVERYDAY = 3                                        # a hand-written everyday sentence counts as so many of the news in every choice
LAMBDAS = 1e-3, 1e-4, 1e-2                          # L2 penalties tried
MIN_RARE = 8                                        # an own classifier needs this many sentences of a second reading
MORE = 3000                                         # sentences of a word named by --more
ENOUGH, RARE = 300, 40                              # labels per word (PER_PAIR_FORM if in a group), unless its rarer reading has fewer than RARE


def squash(text):
    return re.sub(r'\W', '', text.lower())


def test_sentences(lang):
    """The sentences of the test sets, squashed: kept out of training."""
    from eval_heteronyms import DATA, load
    out = {squash(a + t + b) for _, _, _, a, t, b in load(DATA.format(lang))[1]}
    if lang == 'en':
        out |= {squash(r['t']) for r in json.load(open(os.path.join(ROOT, 'tmp/heteronyms/en/truth.json')))}
    return out


def group(lang, senses, word):
    """The two senses of the shared classifier for this word (English record: noun, verb), or None."""
    from zerzabar import voicing
    if lang == 'en' and word in voicing.BY_EAR | voicing.WORDS:
        return None
    return next((g for g in GROUPS.get(lang, ()) if set(g) == set(senses) - {'default'}), None)     # default repeats one


def collect(a):
    import zerzabar
    from zerzabar import voicing
    from zerzabar.text_normalization import normalize_word
    g, tag = zerzabar.G2P(device='cpu', heteronyms_warn=False), '.more' if a.more else ''
    for lang in a.langs:
        table = {w: s for w, s in g.heteronyms.table[lang].items() if w in (a.more or [w])
                 and len(g.heteronyms.readings(lang, w)) > 1 and not (lang == 'en' and w in voicing.WORDS)}
        rx = re.compile('|'.join(sorted(map(re.escape, table), key=len, reverse=True)) if lang.startswith('zh') else
                        r'(?<!\w)(?:' + '|'.join(map(re.escape, table)) + r')(?!\w)', re.I)
        skip, pool, seen = test_sentences(lang), defaultdict(list), set()
        lines = [l.rstrip('\n').split('\t')[-1] for c in CORPORA[lang]
                 for f in glob.glob(os.path.join(LEIPZIG, c, '*sentences.txt')) for l in open(f, encoding='utf-8')]
        random.Random(0).shuffle(lines)
        full = Counter()
        cap = {w: MORE if a.more else PER_PAIR_FORM if lang == 'en' and group(lang, s, w) else PER_WORD for w, s in table.items()}
        for text in lines:
            hits = {normalize_word(x, lang) for x in rx.findall(text)}
            if not any(full[h] < cap.get(h, 0) for h in hits):
                continue
            key = squash(text)
            if key in seen or key in skip or len(text) > 400:
                continue
            seen.add(key)
            words = g.split(text, lang)
            if len(words) < 3:
                continue
            for i, w in enumerate(words):
                n = normalize_word(w, lang)
                if n in table and full[n] < cap[n] and not (len(w) > 1 and w.isupper()):
                    full[n] += 1
                    pool[n].append({'lang': lang, 'word': n, 'i': i, 'words': words})
        rows = [r for w in sorted(pool) for r in pool[w]]
        with open(os.path.join(WORK, f'{lang}{tag}.jsonl'), 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        few = {w: full[w] for w in table if full[w] < 100}
        print(f'{lang}: {len(lines)} sentences, {len(rows)} rows, {len(table)} words; under 100: {few}', flush=True)


def label(a):
    from heteronym_teacher import LanguageModel, described
    from zerzabar.heteronyms import Heteronyms
    from zerzabar.readings import NO_SPACES, WINDOW
    k, n = map(int, a.shard.split('/'))
    tag = '.more' if a.more else ''
    lm, h = LanguageModel(a.lm, a.device), Heteronyms()
    for lang in a.langs:
        rows = [json.loads(l) for l in open(os.path.join(WORK, f'{lang}{tag}.jsonl'), encoding='utf-8')][k::n]
        enough = {w: PER_PAIR_FORM if group(lang, s, w) else ENOUGH for w, s in h.table[lang].items()}
        t, path, done, counts = time.time(), os.path.join(WORK, f'{lang}.labels{tag}.{k}.jsonl'), {}, defaultdict(Counter)
        if os.path.exists(path):                    # continue where it stopped
            for l in open(path, encoding='utf-8'):
                if l.endswith('\n'):
                    r = json.loads(l)
                    done[r['word'], r['i'], tuple(r['words'])] = r
        with open(path, 'w', encoding='utf-8', buffering=1) as f:
            for r in rows:
                c = counts[r['word']]
                if not a.more and sum(c.values()) >= enough[r['word']] / n and (len(c) > 1 and min(c.values()) >= RARE / n):
                    continue                        # enough of every reading
                i, start = r['i'], max(0, r['i'] - WINDOW)
                r = done.get((r['word'], i, tuple(r['words'])), r)
                if 'ipa' not in r:
                    s = list(r['words'][start:i + WINDOW + 1])
                    s[i - start] = f"[{r['words'][i]}]"
                    d = described(h, lang, r['word'])
                    r['ipa'] = d[lm.choose(lang, ('' if lang in NO_SPACES else ' ').join(x for x in s if x),
                                           r['words'][i], [x for _, x in d])][0]
                c[r['ipa']] += 1
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'{lang} shard {k}: {sum(sum(c.values()) for c in counts.values())} of {len(rows)} in {time.time() - t:.0f} s', flush=True)


def tests(lang, g):
    """The rows of the test sets: `hand` (tests/data), and for English `real` (book and news sentences, checked by eye)."""
    from eval_heteronyms import DATA, load
    table = g.heteronyms.table[lang]
    extra, items = load(DATA.format(lang))
    for _, w, sense, a, t, b in items:
        yield {'set': 'hand', 'word': w, 'words': g.split(a + t + b, lang), 'i': len(g.split(a, lang)) if a.strip() else 0,
               'ipa': extra.get((w, sense)) or table[w][sense]}
    if lang == 'en':
        for d in json.load(open(os.path.join(ROOT, 'tmp/heteronyms/en/truth.json'))):
            yield {'set': 'real', 'word': d['w'], 'words': [x if re.search(r'\w', x) else '' for x in d['ws']], 'i': d['i'],
                   'ipa': table[d['w']][d['truth']]}


def corrected(lang, rows, g):
    """The labelled rows, without near copies, the phrases of urdu_phrases.py or grammar_cues.py over the labels, and the hand-written sentences."""
    table = g.heteronyms.table[lang]
    if lang == 'ur':
        from urdu_phrases import label
        for r in rows:
            sense = label(r['words'], r['i']) if r.get('by') != 'rule' else None
            if sense:
                r.update(ipa=table[r['word']][sense], by='rule')
            elif r['word'] == 'سر':                  # the labelling model cannot tell; the note is in the phrases
                r.update(ipa=table['سر']['default'], by='rule')
    if lang in ('fr', 'ru', 'zh', 'zh-Hant'):
        from grammar_cues import label
        for r in rows:
            sense = label(lang, r['word'], table[r['word']], r['words'], r['i'])
            if sense:
                r.update(ipa=table[r['word']][sense], by='rule')
    def whole(r):                                   # not a piece of a longer word: those are joined before (BrokenWords)
        around = ' '.join(r['words'][max(0, r['i'] - 2):r['i'] + 3])
        return g._broken.join(around, lang) == around
    rows, near = [r for r in rows if whole(r) and 'Content-Length' not in r['words']], {}      # nor of a web page's header
    for r in rows:                                  # one row per context of four words on each side, a randomly drawn one first
        key = r['word'], *r['words'][max(0, r['i'] - 4):r['i'] + 5]
        if key not in near or near[key].get('src') == 'mined' != r.get('src'):
            near[key] = r
    rows = list(near.values())
    with open(os.path.join(ROOT, 'sources', 'heteronym_sentences.tsv'), encoding='utf-8') as f:
        for line in f:
            if line.startswith(lang + '\t'):
                _, word, sense, text = line.rstrip('\n').split('\t')
                words, before = g.split(re.sub(r'[][]', '', text), lang), squash(text.split('[')[0])
                i = next(k for k in range(len(words)) if len(squash(''.join(words[:k]))) >= len(before) and words[k])
                rows.append({'lang': lang, 'word': word, 'i': i, 'words': words,
                             'ipa': table[word][sense], 'src': 'written', 'by': 'rule', 'set': 'train'})
                assert words[i].lower() == word, line
    return rows


def vectors(a):
    import zerzabar
    from zerzabar.heteronyms import resolve_device
    from zerzabar.readings import WordVectors, prompt
    g = zerzabar.G2P(device='cpu', heteronyms_warn=False)
    models = {}
    for lang in a.langs:
        e = ENCODERS.get(lang, SMALL)
        files = sorted(glob.glob(os.path.join(WORK, f'{lang}.labels.*.jsonl')))
        rows = [dict(json.loads(l), set='train') for f in files for l in open(f, encoding='utf-8')]
        rows = corrected(lang, rows, g) + list(tests(lang, g))
        asked = [prompt(lang, r['words'], r['i'], e['copies']) for r in rows]
        path, x, old = os.path.join(WORK, f'{lang}.vectors.npz'), None, {}
        if os.path.exists(path):                    # those of the last run, if by the same model
            with np.load(path) as f:
                if 'encoder' in f and json.loads(str(f['encoder'])) == e:
                    before = f['x']
                    x = np.zeros((len(rows), before.shape[1]), np.float32)
                    old = {prompt(lang, r['words'], r['i'], e['copies']): k for k, r in enumerate(json.loads(str(f['rows'])))}
                    for k, q in enumerate(asked):
                        if q in old:
                            x[k] = before[old[q]]
        order = sorted((k for k in range(len(rows)) if asked[k] not in old), key=lambda k: len(asked[k][0]))
        if order and e['model'] not in models:
            model = models.clear()                  # one model at a time in memory
            models[e['model']] = WordVectors(e['model'], e['layer'], e['revision'], resolve_device(a.device))
        model = models.get(e['model'])
        for k in range(0, len(order), a.batch):
            v = model([asked[j] for j in order[k:k + a.batch]])
            x = np.zeros((len(rows), v.shape[1]), np.float32) if x is None else x
            x[order[k:k + a.batch]] = v
        np.savez(path, x=x, rows=json.dumps(rows), encoder=json.dumps(e))
        print(f'{lang}: {x.shape}, {len(order)} new', flush=True)


def fit(x, y, n, lam):
    """Logistic regression (L2, standardized inputs) -> the weights [n - 1, D] and bias of classes 1.. against class 0."""
    import torch
    torch.set_num_threads(1)
    x, y = torch.tensor(x), torch.tensor(y)
    mean, scale = x.mean(0), (x.std(0) + 1e-3) * x.shape[1] ** 0.5
    z, basis = (x - mean) / scale, None
    if len(z) < z.shape[1]:                         # the optimum lies in the span of the rows: solve it there
        basis = torch.linalg.qr(z.T)[0]
        z = z @ basis
    w, b = torch.zeros(z.shape[1], n, requires_grad=True), torch.zeros(n, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z @ w + b, y) + lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = w.detach(), b.detach()
    w = (basis @ w if basis is not None else w) / scale[:, None]
    b = b - mean @ w
    return (w[:, 1:] - w[:, :1]).T.numpy(), (b[1:] - b[:1]).numpy()


def predict(model, x):
    s = x @ model[0].T + model[1]
    return np.where(s.max(1) > 0, s.argmax(1) + 1, 0)


def learn(job):
    """One classifier: (key, x, y, number of readings, fold of each row, whether randomly drawn, whether hand-written) -> key,
    model, held-out predictions. The others were looked for, so they hold more rare readings than text does: the bias is moved
    back to the shares among the random rows, by as much (0, half, all of the log ratio) as reads best the held-out rows of the
    news (random) and of everyday text (hand-written). With the news alone the rare readings of everyday text were lost."""
    key, x, y, n, fold, random_, written = job
    share = [np.log(np.bincount(k, minlength=n) + 1.0) for k in (y, y[random_])]
    if key in SHARES:
        share[1] = np.log(SHARES[key])
    shift = (share[1] - share[1][0]) - (share[0] - share[0][0])
    moves, best = (0, 0.5, 1) if not random_.all() else (0,), None
    for lam in LAMBDAS:
        folds = [(fold == k, fit(x[fold != k], y[fold != k], n, lam)) for k in range(5) if (fold == k).any()]
        for c in moves:
            held = np.zeros(len(y), int)
            for m, (w, b) in folds:
                held[m] = predict((w, b + c * shift[1:]), x[m])
            ok = held == y
            score = int(ok[random_].sum()) + EVERYDAY * int(ok[written].sum()), int(ok[~random_].sum())     # the mined rows break a tie
            if best is None or score > best[0]:
                best = score, lam, c, held
    w, b = fit(x, y, n, best[1])
    return key, (w, (b + best[2] * shift[1:]).astype(np.float32)), best[3]


def train(a):
    from heteronym_teacher import LM_SKIP
    from zerzabar.heteronyms import Heteronyms
    from zerzabar.readings import PATH, ReadingPicker
    h, data, jobs, where = Heteronyms(), {}, [], {}
    for lang in a.langs:
        with np.load(os.path.join(WORK, f'{lang}.vectors.npz')) as f:
            data[lang] = (json.loads(str(f['rows'])), f['x'])
        rows, x = data[lang]
        by = defaultdict(list)
        for k, r in enumerate(rows):
            if r['set'] == 'train' and (r['word'] not in LM_SKIP.get(lang, ()) or r.get('by') == 'rule'):
                g = group(lang, h.table[lang][r['word']], r['word'])
                by[r['word']].append((k, h.readings(lang, r['word']).index(r['ipa'])))
                if g:
                    by[g].append((k, [h.table[lang][r['word']][s] for s in g].index(r['ipa'])))
        for g in [g for g in by if isinstance(g, tuple) and lang in CUES_FIRST]:
            ks, y = map(np.array, zip(*by[g]))
            sure = np.array([rows[k].get('by') == 'rule' for k in ks])
            wrong = set(ks[~sure & (predict(fit(x[ks[sure]], y[sure], 2, 1e-3), x[ks]) != y)])
            print(f'{lang} {g}: {sure.sum()} rows by cues; of the other {(~sure).sum()}, {len(wrong)} left out')
            by = {key: [r for r in v if r[0] not in wrong] for key, v in by.items()}
        for key, ks in by.items():
            idx, y = map(np.array, zip(*ks))
            fold = np.array([int.from_bytes(squash(''.join(rows[k]['words'])).encode()[-8:], 'big') % 5 for k in idx])
            n = 2 if isinstance(key, tuple) else len(h.readings(lang, key))
            src = [rows[k].get('src') for k in idx]
            drawn, written = np.array([s not in ('mined', 'written') for s in src]), np.array([s == 'written' for s in src])
            where[lang, key] = (idx, y, drawn, written)
            if np.sort(np.bincount(y, minlength=n))[-2] >= MIN_RARE:
                jobs.append(((lang, key), x[idx], y, n, fold, drawn, written))
    models, held = {}, {}
    with ProcessPoolExecutor(min(24, os.cpu_count() or 1), mp_context=multiprocessing.get_context('spawn')) as ex:
        for key, m, p in ex.map(learn, sorted(jobs, key=lambda j: -len(j[2]))):
            models[key], held[key] = m, p
    # own classifier, shared one or the default: what reads the held-out sentences of the word best
    words, rows_of, first = defaultdict(dict), defaultdict(list), {}      # model -> [(weights, bias)]
    cv = defaultdict(Counter)
    for (lang, w), (idx, y, drawn, written) in where.items():
        if isinstance(w, tuple):
            continue
        ipas, g = h.readings(lang, w), group(lang, h.table[lang][w], w)
        value = drawn + EVERYDAY * written                # on the sentences drawn at random, and the hand-written ones
        score = {None: int((y == 0) @ value)}
        if g and (lang, g) in models:
            at = {k: j for j, k in enumerate(where[lang, g][0])}
            p = held[lang, g][[at[k] for k in idx]]
            score[g] = int((p == where[lang, g][1][[at[k] for k in idx]]) @ value)
        if (lang, w) in models:
            score[w] = int((held[lang, w] == y) @ value)
        n = int(drawn.sum())
        # On a tie with the default the classifier wins: as often right, and it finds the rarer reading, which the default never
        # does. An own one must be clearly better than the shared one.
        best = g if g in score and score[g] >= score[None] else None
        if w in score and score[w] >= score[best] + (0.03 * n if best else 0):
            best = w
        right = y == 0 if best is None else held[lang, w] == y if best == w else p == where[lang, g][1][[at[k] for k in idx]]
        cv[lang].update(n=n, default=int((y == 0)[drawn].sum()), auto=int(right[drawn].sum()), written=int(written.sum()), read=int(right[written].sum()))
        if best:                                    # the rarer readings among them: how many found, how many wrongly seen
            got = held[lang, w] if best == w else np.array([ipas.index(h.table[lang][w][g[v]]) for v in p])
            cv[lang].update(rare=int((y > 0)[drawn].sum()), found=int(((y > 0) & (got == y))[drawn].sum()),
                            false=int(((y == 0) & (got > 0))[drawn].sum()))
        cv[lang]['own' if best == w else 'shared' if best else 'none'] += 1
        if best is None:
            print(f'  {lang} {w}: left at the default ({score[None]} of {n}; ' + ', '.join(
                f'{"own" if k == w else "shared"} {v}' for k, v in score.items() if k) + ')')
            continue
        if (lang, best) not in first:
            out = rows_of[ENCODERS.get(lang, SMALL)['model']]
            first[lang, best] = len(out)
            out.extend(zip(*models[lang, best]))
        words[lang][w] = [first[lang, best], ipas if best == w else [h.table[lang][w][s] for s in g]]
    for lang, g in models:                          # the forms the corpora do not have
        for w, senses in h.table[lang].items() if isinstance(g, tuple) else ():
            if group(lang, senses, w) == g and (lang, w) not in where and (lang, g) in first and w not in LM_SKIP.get(lang, ()):
                words[lang][w] = [first[lang, g], [senses[s] for s in g]]
    used = {ENCODERS.get(lang, SMALL)['model']: ENCODERS.get(lang, SMALL) for lang in words}
    arrays = {}
    for k, name in enumerate(used):
        w, b = np.array([r[0] for r in rows_of[name]]), np.array([r[1] for r in rows_of[name]], np.float32)
        scale = np.abs(w).max(1).astype(np.float32)
        arrays.update({f'weights{k}': (w / scale[:, None]).astype(np.float16), f'scale{k}': scale, f'bias{k}': b})
    meta = {'encoders': list(used.values()), 'uses': {lang: list(used).index(ENCODERS.get(lang, SMALL)['model']) for lang in words},
            'words': words}
    np.savez_compressed(a.out or PATH, meta=json.dumps(meta, ensure_ascii=False), **arrays)
    print(f'{len(first)} classifiers, {os.path.getsize(a.out or PATH) / 1e3:.0f} kB')
    # the test sets, as the saved file reads them
    picker = ReadingPicker(a.out)
    for lang, (rows, x) in data.items():
        c = cv[lang]
        print(f"{lang}: {len(words[lang])} words ({c['shared']} shared, {c['own']} own; {c['none']} left at the default)  "
              f"held out n {c['n']} default {c['default'] / c['n']:.1%} auto {c['auto'] / c['n']:.1%}  "
              f"rarer readings found {c['found']} of {c['rare']}, wrongly seen {c['false']}"
              + (f"  hand-written {c['read']} of {c['written']}" if c['written'] else ''))
        for kind in ('hand', 'real'):
            n, d, right, wrong = 0, 0, 0, Counter()
            for r, v in zip(rows, x):
                if r['set'] != kind or not h.readings(lang, r['word']):
                    continue
                usual = h.readings(lang, r['word'])[0]
                got = picker.choose(lang, r['word'], v) if picker.knows(lang, r['word']) else usual
                n, d, right = n + 1, d + (usual == r['ipa']), right + (got == r['ipa'])
                wrong[r['word']] += got != r['ipa']
            if n:
                print(f'  {kind}: n {n}  default {d / n:.1%}  auto {right / n:.1%}   wrong: {dict((+wrong).most_common(12))}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['collect', 'label', 'vectors', 'train'])
    ap.add_argument('--langs', nargs='+', default=list(CORPORA))
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--lm', help='the GGUF file of the labelling model')
    ap.add_argument('--more', nargs='+', help='collect, label: more sentences of these words only (besides the others)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=64, help='vectors: sentences at a time (16 fit in 3 GB)')
    ap.add_argument('--out', help='train: the file to write (default: the one of the package)')
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    globals()[a.stage](a)


if __name__ == '__main__':
    main()
