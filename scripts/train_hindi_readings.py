"""One scorer for the readings of every Urdu word, trained on Hindi sentences written in Urdu letters.

    python scripts/build_hindi_readings.py                          # the readings (tmp/heteronyms/hindi/readings.json)
    python scripts/train_hindi_readings.py rows                     # sentences of each reading
    python scripts/train_hindi_readings.py vectors --shard 0/2      # Qwen's vectors of them, in both scripts (GPU)
    python scripts/train_hindi_readings.py urdu                     # unlabelled Urdu sentences; then: vectors --urdu
    python scripts/train_hindi_readings.py train                    # the files of the package
    python scripts/train_hindi_readings.py check                    # how it reads new sentences, Hindi and real Urdu
"""
import argparse
import json
import os
import random
import re
import sys
import zlib
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from build_hindi_readings import DEVA, ENDINGS, OUT, fold, lines, parse
WORK = os.path.dirname(OUT)
PER_READING = 60                                    # sentences of a reading: half for its meaning vector, half to learn from
UNSETTLED = {'اس', 'ان', 'اسے', 'اسی', 'انہیں', 'انھیں', 'اسکے', 'اسکی', 'اسکا', 'انکے', 'انکی', 'انکا', 'ادھر'}   # this / that: the text rarely tells


def family(word):
    f = fold(word)[0]
    for e in sorted(ENDINGS, key=len, reverse=True):
        e = fold('ب' + e)[0][1:]
        if e and f.endswith(e) and len(f) - len(e) > 1:
            return f[:-len(e)]
    return f


TOKEN = re.compile(r"[\w\u0900-\u0963\u064b-\u0652\u0670]+")


def rows(a):
    """rows.jsonl: sentences of each reading, as words (what the picker is shown), in Urdu (u) and Hindi (h) letters."""
    d = json.load(open(OUT))
    mapping = {x[0]: x[1] for x in json.load(open(os.path.join(WORK, 'match.json')))}
    want = {h: (w, k) for w, e in d.items() if len(e['readings']) > 1 for k, r in enumerate(e['readings']) for h in r['hindi']}
    text = list(dict.fromkeys(l for l in lines('hin_*') if 20 < len(l) < 260))
    random.Random(0).shuffle(text)
    count, out = defaultdict(int), []

    def urdu(h):
        p = parse(h) if h not in mapping else None
        return mapping.get(h) or (p[0] if p else h)
    for l in text:
        words = TOKEN.findall(l)
        if not 4 <= len(words) <= 45:
            continue
        seen, u = set(), None
        for i, h in enumerate(words):
            t = want.get(h)
            if t and t not in seen and count[t] < PER_READING:
                seen.add(t)
                u = u or [urdu(x) for x in words]
                out.append({'w': t[0], 'k': t[1], 'n': count[t], 'i': i, 'h': words, 'u': u})
                count[t] += 1
    with open(os.path.join(WORK, 'rows.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
    print(len(out), 'rows', len({r['w'] for r in out}), 'words')


def urdu(a):
    """urdu.jsonl: unlabelled Urdu sentences of the same words, for the shares of their readings in Urdu."""
    from train_heteronyms import test_sentences, squash
    from zerzabar.text_normalization import normalize_word
    d = json.load(open(OUT))
    want = {w for w, e in d.items() if len(e['readings']) > 1} - UNSETTLED
    text = list(dict.fromkeys(l for l in lines('urd*') if 20 < len(l) < 260))
    random.Random(0).shuffle(text)
    skip, count, out = test_sentences('ur'), defaultdict(int), []
    for l in text:
        words = TOKEN.findall(l)
        if not 4 <= len(words) <= 45:
            continue
        for i, w in enumerate(words):
            w = normalize_word(w, 'ur')
            if w in want and count[w] < PER_READING and squash(l) not in skip:
                count[w] += 1
                out.append({'w': w, 'i': i, 'u': words})
    with open(os.path.join(WORK, 'urdu.jsonl'), 'w', encoding='utf-8') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in out)
    print(len(out), 'Urdu rows', len(count), 'words')


def load_rows():
    return [json.loads(l) for l in open(os.path.join(WORK, 'rows.jsonl'), encoding='utf-8')]


def vectors(a):
    from train_heteronyms import LARGE
    from zerzabar.readings import WordVectors, prompt
    k, n = map(int, a.shard.split('/'))
    name = 'urdu' if a.urdu else 'vectors'
    model, data = WordVectors(LARGE['model'], LARGE['layer'], LARGE['revision'], 'cuda'), (load_rows() if not a.urdu else [json.loads(l) for l in open(os.path.join(WORK, 'urdu.jsonl'), encoding='utf-8')])[k::n]
    asked = [prompt('ur', r[side], r['i'], LARGE['copies']) for side in ('u' if a.urdu else 'uh') for r in data]
    order, x = sorted(range(len(asked)), key=lambda i: len(asked[i][0])), None
    i = 0
    while i < len(order):
        size = max(8, min(256, 40000 // len(asked[order[min(i + 128, len(order) - 1)]][0])))
        part = order[i:i + size]
        v = model([asked[j] for j in part])
        x = np.zeros((len(asked), v.shape[1]), np.float16) if x is None else x
        x[part] = v
        i += size
    np.save(os.path.join(WORK, f'{name}.{k}of{n}.npy'), x)
    print(x.shape, 'finite', np.isfinite(x[::50]).all())


def data():
    """-> the rows, their vectors in Urdu and in Hindi script, and the readings: (word, number) -> number of the reading."""
    r = load_rows()
    x = stacked('vectors')
    return r, *x


def stacked(name):
    """The vectors of all shards, in the order of the rows: [one array per script]."""
    n = len([f for f in os.listdir(WORK) if f.startswith(name + '.') and f.endswith('.npy')])
    parts_ = [np.load(os.path.join(WORK, f'{name}.{k}of{n}.npy')).astype(np.float32) for k in range(n)]
    sides = 2 if name == 'vectors' else 1
    out = []
    for side in range(sides):
        cut = [p[side * len(p) // sides:(side + 1) * len(p) // sides] for p in parts_]
        x = np.zeros((sum(map(len, cut)), cut[0].shape[1]), np.float32)
        for k, c in enumerate(cut):
            x[k::n] = c
        out.append(x)
    return out


class Scorer:
    """score(sentence, reading) = <P sentence, Q meaning> + a * log share; P and Q are shared by all words."""

    def __init__(self, dim=128, epochs=12, drop=0.3, wd=0.05, others=0.3, seed=0, device='cuda'):
        self.__dict__.update(dim=dim, epochs=epochs, drop=drop, wd=wd, others=others, seed=seed, device=device)

    def fit(self, x, gold, cands, share, meaning):
        """x [N, D] sentences, gold [N] readings, cands [N, C] the readings of the word (-1: none), share [R], meaning [R, D]."""
        import torch
        import torch.nn.functional as F
        torch.manual_seed(self.seed)
        t = lambda v: torch.tensor(v, device=self.device)
        self.mx, self.sx = x.mean(0), x.std(0) + 1e-3
        used = np.unique(cands[cands >= 0])
        self.mm, self.sm = meaning[used].mean(0), meaning[used].std(0) + 1e-3
        X, M = t((x - self.mx) / self.sx), t((meaning - self.mm) / self.sm)
        gold, cands, logs = t(gold), t(cands), t(np.log(share).astype(np.float32))
        P = torch.nn.Linear(X.shape[1], self.dim).to(self.device)
        Q = torch.nn.Linear(X.shape[1], self.dim).to(self.device)
        a = torch.nn.Parameter(torch.ones(1, device=self.device))
        opt = torch.optim.AdamW([{'params': [*P.parameters(), *Q.parameters()], 'weight_decay': self.wd}, {'params': [a], 'weight_decay': 0}], lr=1e-3)
        steps, bs = self.epochs * (len(X) // 512 + 1), 512
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        for step in range(steps):
            b = torch.randint(len(X), (bs,), device=self.device)
            p, c = F.normalize(P(F.dropout(X[b], self.drop)), dim=1) * 12, cands[b]
            q = F.normalize(Q(F.dropout(M[c.clamp(min=0)], self.drop)), dim=2)
            s = (q @ p[:, :, None])[..., 0] + a * logs[c.clamp(min=0)]
            loss = F.cross_entropy(s.masked_fill(c < 0, -1e9), (c == gold[b, None]).float().argmax(1))
            if self.others:                         # also apart from the readings of other words
                g = F.normalize(Q(F.dropout(M[gold[b]], self.drop)), dim=1)
                same = (gold[b][:, None] == gold[b][None]) & ~torch.eye(bs, dtype=bool, device=self.device)
                loss = loss + self.others * F.cross_entropy((p @ g.T).masked_fill(same, -1e9), torch.arange(bs, device=self.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        c = lambda v: v.detach().cpu().numpy()
        self.P, self.p0, self.Q, self.q0, self.a = c(P.weight), c(P.bias), c(Q.weight), c(Q.bias), float(a.detach())
        self.scale = 12 / np.linalg.norm((x[:4000] - self.mx) / self.sx @ self.P.T + self.p0, axis=1).mean()      # so that it is linear
        return self

    def meaning(self, m):
        v = (m - self.mm) / self.sm @ self.Q.T + self.q0
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def parts(w, e, key):
    """The reading `key` of word w (its entry e) as answers to shared questions: [(question, answer)]. A verb form asks which
    stem (S: all forms of the verb), and which ending: ẽ or ĩ is one question for all verbs (T)."""
    if 'stem' not in e:
        return [('W:' + w, key)]
    k, heads = e['head'], {r['key'][:e['head']] for r in e['readings']}
    tails, out = {r['key'][k:] for r in e['readings']}, []
    if len(heads) > 1:
        out.append(('S:' + e['stem'], key[:k]))
    if len(tails) > 1:
        out.append(('T:یں' if w.endswith('یں') and {t[-2:] for t in tails} == {'E.', 'I.'} else 'W:' + w, key[k:][-2:] if w.endswith('یں') else key[k:]))
    return out


class Questions:
    """All questions with their sentences: rows (number of the sentence, question, answer)."""

    def __init__(self, r, d, min_rows=6):
        of = defaultdict(lambda: defaultdict(list))
        for i, x in enumerate(r):
            e = d[x['w']]
            for q, ans in parts(x['w'], e, e['readings'][x['k']]['key']):
                of[q][ans].append(i)
        self.of = {q: {a: ix for a, ix in sorted(v.items()) if len(ix) >= min_rows} for q, v in of.items()}
        self.of = {q: v for q, v in sorted(self.of.items()) if len(v) > 1}
        self.words = {}                             # word -> its readings that can be told apart: [(number, [(question, answer)], share)]
        for w, e in d.items():
            if len(e['readings']) < 2:
                continue
            got = [(k, parts(w, e, x['key']), x['n']) for k, x in enumerate(e['readings'])]
            got = [g for g in got if all(q in self.of and a in self.of[q] for q, a in g[1])]
            if len(got) > 1 and all(g[1] for g in got):
                n = sum(g[2] for g in got)
                self.words[w] = [(k, p, c / n) for k, p, c in got]

    def tables(self, h, train):
        """For the shared scorer, on the sentences where train[i]: ids of the answers, their meanings, sentence / gold / candidates."""
        ids, meaning, query, gold, cands = {}, [], [], [], []
        for q, v in self.of.items():
            for a, ix in v.items():
                ids[q, a] = len(ids)
                ix = [i for i in ix if train[i]]
                meaning.append(h[ix].mean(0) if ix else np.zeros(h.shape[1], np.float32))
            c = [ids[q, a] for a in v]
            for a, ix in v.items():
                ix = [i for i in ix if train[i]]
                query += ix
                gold += [ids[q, a]] * len(ix)
                cands += [c + [-1] * (10 - len(c))] * len(ix)
        return ids, np.array(meaning), np.array(query), np.array(gold), np.array(cands)


def own(job):
    """The classifier of one question -> weights [answers, D] and bias, as if every answer were equally usual."""
    from train_heteronyms import fit
    x, y, n, lam = job
    if len(set(y)) < 2:
        return np.zeros((n, x.shape[1]), np.float32), np.zeros(n, np.float32)
    w, b = fit(x, y, n, lam)
    w, b = np.concatenate([np.zeros((1, x.shape[1])), w]), np.concatenate([[0], b]) - np.log(np.bincount(y, minlength=n) + 1.)
    return (w - w.mean(0)).astype(np.float32), (b - b.mean()).astype(np.float32)


def learn(qs, u, h, train, pool, lam=1e-3, shared=0.5, evidence=1.):
    """-> {(question, answer): (weights, bias)}: the question's own classifier plus `shared` times the scorer of all questions,
    which is linear in the sentence too. `evidence` scales both: the penalty leaves them too unsure to outweigh the usual reading."""
    ids, meaning, query, gold, cands = qs.tables(h, train)
    names = list(qs.of)
    jobs = []
    for q in names:
        ix = [([i for i in v if train[i]], k) for k, v in enumerate(qs.of[q].values())]
        x = u[[i for v, _ in ix for i in v]]
        jobs.append((x, np.array([k for v, k in ix for _ in v]), len(ix), lam))
    out = {}
    s = Scorer(others=0).fit(u[query], gold, cands, np.ones(len(ids)) / 2, meaning)
    m = s.meaning(meaning) * s.scale
    W, B = m @ s.P / s.sx, m @ s.p0
    B = B - W @ s.mx
    for q, (w, b) in zip(names, pool.map(own, jobs, chunksize=4)):
        at = [ids[q, a] for a in qs.of[q]]
        sw, sb = W[at], B[at]
        for k, a in enumerate(qs.of[q]):
            out[q, a] = evidence * (w[k] + shared * (sw[k] - sw.mean(0))), evidence * (b[k] + shared * (sb[k] - sb.mean()))
    return out


def word_scores(model, reading_parts, x):
    """[N, readings]: the evidence of the sentences x for each reading, without its share."""
    return np.stack([sum(x @ model[p][0] + model[p][1] for p in ps) for ps in reading_parts], 1)


def adapt(s, share, strength=20, rounds=50):
    """The shares of the readings in other text, from the evidence s of its sentences (EM; `share` counts as so many sentences)."""
    p = share.copy()
    for _ in range(rounds):
        z = s + np.log(p)
        z = np.exp(z - z.max(1, keepdims=True))
        p = ((z / z.sum(1, keepdims=True)).sum(0) + strength * share) / (len(s) + strength)
    return p


def check(a):
    """Held-out Hindi sentences, then real Urdu: the labelled sentences of the words of heteronyms.tsv, which take no part in this."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    r, u, h = data()
    d = json.load(open(OUT))
    qs = Questions(r, d)
    print(f'{len(qs.of)} questions, {len(qs.words)} words')
    fold = np.array([zlib.crc32(' '.join(x['h']).encode()) % 3 for x in r])
    with np.load(os.path.join(ROOT, 'tmp/heteronyms/auto/ur.vectors.npz')) as f:
        ur, ux = json.loads(str(f['rows'])), f['x']
    with ProcessPoolExecutor(32, mp_context=multiprocessing.get_context('spawn')) as pool:
        for lam, shared in ((1e-2, 0.), (1e-2, .5), (1e-2, 1.), (3e-2, .5), (3e-2, 1.)):
            tot = np.zeros(4)
            model = learn(qs, u, h, fold != 0, pool, lam, shared)
            by = defaultdict(list)
            for i in np.flatnonzero(fold == 0):
                by[r[i]['w']].append(i)
            gains = {}
            for w, ix in by.items():
                if w not in qs.words or w in UNSETTLED:
                    continue
                ks = [k for k, _, _ in qs.words[w]]
                ix = [i for i in ix if r[i]['k'] in ks]
                y = np.array([ks.index(r[i]['k']) for i in ix])
                if len(set(y)) < 2:
                    continue
                share = np.array([c for _, _, c in qs.words[w]])
                got = (word_scores(model, [p for _, p, _ in qs.words[w]], u[ix]) + np.log(share)).argmax(1)
                v = share[y] / np.bincount(y, minlength=len(ks))[y]
                gains[w] = ((share.argmax() == y) * v).sum() / v.sum(), ((got == y) * v).sum() / v.sum(), (got == y)[y != share.argmax()].mean()
            g = np.array(list(gains.values()))
            n = np.array([d[w]['count'] for w in gains])
            print(f'own {lam} + {shared} shared: {len(g)} words, usual {g[:, 0].mean():.1%} -> {g[:, 1].mean():.1%}, by Urdu frequency {np.average(g[:, 0], weights=n):.1%} -> {np.average(g[:, 1], weights=n):.1%}, rarer found {g[:, 2].mean():.1%}')
            for kind in ('drawn', 'hand'):
                lines_, t = [], np.zeros(5)
                for w in sorted({x['word'] for x in ur}):
                    if w not in qs.words:
                        continue
                    ip = [d[w]['readings'][k]['ipa'] for k, _, _ in qs.words[w]]
                    same = lambda p: re.sub('[ˈˌː]', '', p).replace('ə', 'ʌ').replace('ll', 'l').replace('kk', 'k')
                    ix = [i for i, x in enumerate(ur) if x['word'] == w and (x['set'] == 'hand' if kind == 'hand' else x['set'] == 'train' and x.get('src') is None)]
                    y = [next((k for k, p in enumerate(ip) if same(p) == same(ur[i]['ipa'])), -1) for i in ix]
                    ix, y = [i for i, k in zip(ix, y) if k >= 0], np.array([k for k in y if k >= 0])
                    if len(set(y)) < 2:
                        continue
                    share = np.array([c for _, _, c in qs.words[w]])
                    s = word_scores(model, [p for _, p, _ in qs.words[w]], ux[ix])
                    drawn = [i for i, x in enumerate(ur) if x['word'] == w and x['set'] == 'train' and x.get('src') is None]
                    new = adapt(word_scores(model, [p for _, p, _ in qs.words[w]], ux[drawn]), share)
                    a_, b_ = (s + np.log(share)).argmax(1) == y, (s + np.log(new)).argmax(1) == y
                    c_ = y == np.bincount(y).argmax()
                    t += [len(y), c_.sum(), a_.sum(), b_.sum(), 0]
                    lines_.append(f'{w} n{len(y)} {c_.mean():.0%} {a_.mean():.0%} {b_.mean():.0%} {np.round(share, 2)}->{np.round(new, 2)}')
                print(f'   real Urdu, {kind}: n {t[0]:.0f}, best single reading {t[1] / t[0]:.1%}, Hindi-trained {t[2] / t[0]:.1%}, shares adapted {t[3] / t[0]:.1%}')
                if shared == .5 and lam == 1e-2:
                    print('      ' + '\n      '.join(lines_))


LAMBDA, SHARED, EVIDENCE, STRENGTH, MARGIN = 1e-3, .5, 2., 20, 2.                # chosen on the labelled Urdu sentences of the words of heteronyms.tsv
FOLDS = 3


def usable(qs, d, r, u, h, fold, pool):
    """The questions whose answers held-out sentences confirm: clearly better than the usual answer, or
    as good while finding the rarer. The last rule is for what news hardly mentions (flowers that bloom): shares apart, a good part of
    the rarer is found and the usual is almost never disturbed."""
    right = defaultdict(list)                       # question -> [(answer, picked)]
    share = {}
    for q, v in qs.of.items():
        names = list(v)
        if q[0] == 'S':
            e = next(e for e in d.values() if e.get('stem') == q[2:])
            n = np.array([e['shares'].get(a, 1) for a in names], float)
        elif q[0] == 'T':
            n = np.ones(len(names))
        else:
            n = np.array([sum(c for _, ps, c in qs.words[q[2:]] if (q, a) in ps) for a in names]) if q[2:] in qs.words else np.ones(len(names))
        share[q] = n.clip(1e-3) / n.sum()
    for k in range(FOLDS):
        m = learn(qs, u, h, fold != k, pool, LAMBDA, SHARED, EVIDENCE)
        for q, v in qs.of.items():
            W, b = np.stack([m[q, a][0] for a in v]), np.array([m[q, a][1] for a in v])
            for j, ix in enumerate(v.values()):
                ix = [i for i in ix if fold[i] == k]
                if ix:
                    right[q] += [(j, p) for p in (u[ix] @ W.T + b + np.log(share[q])).argmax(1)]
    good = {}
    for q, v in right.items():
        y, p = np.array(v).T
        w = share[q][y] / np.bincount(y, minlength=len(share[q]))[y]
        top = share[q].argmax()
        base, acc = (w * (y == top)).sum() / w.sum(), (w * (y == p)).sum() / w.sum()
        found = (p == y)[y != top].mean() if (y != top).any() else 0
        kept = (p == y)[y == top].mean()
        if acc >= base + .02 or acc >= base - .005 and found >= .3 or found >= .35 and kept >= .93:
            good[q] = base, acc, found, len(y)
    return good


def train(a):
    """-> zerzabar/mappings/readings_ur.tsv (the readings) and readings_ur.npz (the classifiers)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from train_heteronyms import LARGE
    from zerzabar.heteronyms import Heteronyms
    from zerzabar.readings import SHARED_PATH
    r, u, h = data()
    d, table = json.load(open(OUT)), Heteronyms().table['ur']
    qs = Questions(r, d)
    fold = np.array([zlib.crc32(' '.join(x['h']).encode()) % FOLDS for x in r])
    lines_, ux = [json.loads(l) for l in open(os.path.join(WORK, 'urdu.jsonl'), encoding='utf-8')], stacked('urdu')[0]
    at = defaultdict(list)
    for i, x in enumerate(lines_):
        at[x['w']].append(i)
    with ProcessPoolExecutor(32, mp_context=multiprocessing.get_context('spawn')) as pool:
        good = usable(qs, d, r, u, h, fold, pool)
        model = learn(qs, u, h, np.ones(len(r), bool), pool, LAMBDA, SHARED, EVIDENCE)
    rows, weights, scale, words, text = {}, [], [], {}, []
    for w, rs in sorted(qs.words.items(), key=lambda x: -d[x[0]]['count']):
        if w in table or w in UNSETTLED or not all(q in good for _, ps, _ in rs for q, _ in ps):
            continue
        share, now = np.array([c for *_, c in rs]), np.array([d[w]['readings'][k]['now'] for k, *_ in rs])
        ps = [p for _, p, _ in rs]
        if at[w]:
            share = adapt(word_scores(model, ps, ux[at[w]]), share, STRENGTH)
        bias = np.log(share) + MARGIN * now + np.array([sum(model[p][1] for p in x) for x in ps])
        out = []
        for (k, x, _), b in zip(rs, bias):
            for p in x:
                if p not in rows:
                    rows[p] = len(rows)
                    top = np.abs(model[p][0]).max() / 127
                    weights.append(np.round(model[p][0] / top).astype(np.int8))
                    scale.append(top)
            out.append([d[w]['readings'][k]['ipa'], [rows[p] for p in x], round(float(b), 3)])
        words[w] = out
        ipas = list(dict.fromkeys([d[w]['ipa']] + [x[0] for x in out]))
        text.append('\t'.join(['ur', w, *ipas]))
    # for a native reader: sentences whose reading changes, the words that change most text first
    sheet, changed = [], []
    for w, out in words.items():
        if at[w]:
            x = ux[at[w]]
            got = np.stack([sum(x @ (weights[j].astype(np.float32) * scale[j]) for j in o[1]) + o[2] for o in out], 1).argmax(1)
            new = [i for i, g_ in enumerate(got) if out[g_][0] != d[w]['ipa']]
            changed += [{'w': w, 'weight': d[w]['count'] / len(x), 'old': d[w]['ipa'], 'new': out[got[i]][0], **lines_[at[w][i]]} for i in new]
            for i in new[:3]:
                y = lines_[at[w][i]]
                a_ = max(0, y['i'] - 8)
                sheet.append((len(new) / len(x) * d[w]['count'], w, d[w]['ipa'], out[got[i]][0], f'{len(new) / len(x):.0%}',
                              ' '.join(y['u'][a_:y['i']] + ['[' + y['u'][y['i']] + ']'] + y['u'][y['i'] + 1:y['i'] + 7])))
    sheet.sort(key=lambda x: (-x[0], x[1]))
    with open(os.path.join(WORK, 'review_auto.tsv'), 'w', encoding='utf-8') as f:
        f.write('mark\tword\tnow\theteronyms_auto\tchanged in\tsentence\n')
        f.writelines('\t'.join(('', *x[1:])) + '\n' for x in sheet)
    json.dump(changed, open(os.path.join(WORK, 'changed.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    e = {k: LARGE[k] for k in ('model', 'revision', 'layer', 'copies')}
    np.savez_compressed(SHARED_PATH, weights=np.array(weights), scale=np.array(scale, np.float32), meta=json.dumps({'encoder': e, 'words': {'ur': words}}, ensure_ascii=False))
    with open(SHARED_PATH.replace('.npz', '.tsv'), 'w', encoding='utf-8') as f:
        f.write('# lang, word, its readings: the one without heteronyms_auto first. Built by scripts/train_hindi_readings.py from Hindi text\n')
        f.write('\n'.join(sorted(text)) + '\n')
    n = sum(d[w]['count'] for w in d)
    print(f'{len(good)} of {len(qs.of)} questions, {len(words)} words ({sum(d[w]["count"] for w in words) / 28086131:.2%} of Urdu text), {len(rows)} rows, {os.path.getsize(SHARED_PATH) / 1e6:.2f} MB')
    g = np.array([v[:3] for v in good.values()])
    print(f'held-out Hindi, their questions: usual {g[:, 0].mean():.1%} -> {g[:, 1].mean():.1%}, rarer found {g[:, 2].mean():.1%}')
    print({q: tuple(round(float(x), 2) for x in v) for q, v in good.items() if q[0] != 'W'})
    json.dump({'good': {q: [float(x) for x in v] for q, v in good.items()}}, open(os.path.join(WORK, 'good.json'), 'w'), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--urdu', action='store_true', help='vectors: of urdu.jsonl')
    a = ap.parse_args()
    globals()[a.stage](a)


if __name__ == '__main__':
    main()
