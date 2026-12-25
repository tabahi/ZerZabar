"""Training data of the fallback model: every language at once, on the 270 gold tokens.

    python training/preprocessing/prepare_fallback.py        # -> tmp/preprocessed/fallback/
    python training/preprocessing/prepare_fallback.py --all  # -> tmp/preprocessed/fallback_all/

The fallback model reads languages that have no group model. Two kinds of data:

1. The language groups' own data (tmp/preprocessed/<group>/, prepare_dicts.py), splits kept.
   Their local tokens are gold tokens, so rows are copied as they are. At most
   --max-rows per language and source (chosen by a hash of the word). The cjk group is
   left out, and so are Japanese words with kanji: the fallback reads no Han characters.
   Languages in FROM_WIKIPRON are not copied either; they come from 2.
2. WikiPron (sources/wikipron/, CC BY-SA 4.0) for languages no group model reads: WIKIPRON
   below. One file per language and script, the broad transcription unless the narrow one has over
   1.3 times its words (one notation per language: mixed labels cost accuracy). Labels go decompose_ipa ->
   map_phoneme, like every dictionary; a variant with a sound outside the gold inventory is dropped.

Held-out languages (HELDOUT) are never trained on. They measure reading of unseen languages:
the 'valid' ones during training (they help pick the checkpoint), the 'test' ones only at the end.
They are encoded with the tag <lang:und> (training/data/vocab.py).
With --all nothing is held out: these languages are split and trained on like the other new ones (the
model to ship; how it reads unseen languages can then only be quoted from the held-out run).

Output as prepare_dicts.py: <split>/<lang>.tsv, chars.tsv, meta.json, report.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from zerzabar import lang_group_inventory as LGI                   # noqa: E402
from zerzabar import phoneme_inventory_gold as PI                  # noqa: E402
from zerzabar import text_normalization as TN                      # noqa: E402
from zerzabar.ipa import TONE_INDEX, TONE_VOCAB, decompose_ipa, normalize_tone   # noqa: E402
from training.preprocessing import own_readings                    # noqa: E402
from training.preprocessing.prepare_dicts import junk_reason, render_ipa   # noqa: E402

PRE = os.path.join(REPO, 'tmp', 'preprocessed')
WIKIPRON_DIR = os.path.join(REPO, 'sources', 'wikipron')
SKIP_GROUPS = {'cjk', 'fallback', 'fallback_all'}
MIN_WORDS = 80
# Group languages that the fallback takes from WikiPron instead of the group's data.
# ar: the abjad data is mostly a private dictionary, which is for the abjad models only.
FROM_WIKIPRON = {'ar'}

# WikiPron file prefix -> BCP 47 code. Left out: languages with a group model (Albanian, Persian, ...; Arabic is the exception, FROM_WIKIPRON),
# Min Nan (Han), Japanese kana files (another notation than our Japanese), Jawi Malay.
WIKIPRON = {
    'aar': 'aa', 'acw': 'acw', 'afb': 'afb', 'ajp': 'ajp', 'akk': 'akk', 'ale': 'ale', 'aot': 'aot', 'apw': 'apw',
    'ara': 'ar', 'arc': 'arc', 'ary': 'ary', 'arz': 'arz', 'asm': 'as', 'ast': 'ast', 'ayl': 'ayl', 'ban': 'ban',
    'bcl': 'bcl', 'bdq': 'bdq', 'ben': 'bn', 'blt': 'blt', 'bre': 'br', 'bur': 'my', 'cbn': 'cbn', 'ceb': 'ceb',
    'chb': 'chb', 'cho': 'cho', 'cnk': 'cnk', 'cop': 'cop', 'cor': 'kw', 'cos': 'co', 'crk': 'crk', 'crx': 'crx',
    'csb': 'csb', 'div': 'dv', 'dlm': 'dlm', 'dng': 'dng', 'dsb': 'dsb', 'dum': 'dum', 'dzo': 'dz', 'ett': 'ett',
    'ewe': 'ee', 'fao': 'fo', 'fro': 'fro', 'frr': 'frr', 'fry': 'fy', 'gla': 'gd', 'glv': 'gv', 'gml': 'gml',
    'goh': 'goh', 'got': 'got', 'gsw': 'gsw', 'guj': 'gu', 'hau': 'ha', 'haw': 'haw', 'heb': 'he', 'hrx': 'hrx',
    'hts': 'hts', 'huu': 'huu', 'ilo': 'ilo', 'izh': 'izh', 'jam': 'jam', 'jje': 'jje', 'kal': 'kl', 'kan': 'kn',
    'kas': 'ks', 'kbd': 'kbd', 'khb': 'khb', 'khm': 'km', 'kik': 'ki', 'kir': 'ky', 'kld': 'kld', 'kmr': 'kmr',
    'kpv': 'kpv', 'krl': 'krl', 'kxd': 'kxd', 'lad': 'lad', 'lao': 'lo', 'lav': 'lv', 'lif': 'lif', 'lij': 'lij',
    'lim': 'li', 'liv': 'liv', 'lmo': 'lmo', 'lmy': 'lmy', 'lsi': 'lsi', 'ltg': 'ltg', 'lwl': 'lwl', 'mah': 'mh',
    'mak': 'mak', 'mal': 'ml', 'mar': 'mr', 'mdf': 'mdf', 'mfe': 'mfe', 'mga': 'mga', 'mic': 'mic', 'mlg': 'mg',
    'mnc': 'mnc', 'mnw': 'mnw', 'mon': 'mn', 'mqs': 'mqs', 'mww': 'mww', 'nap': 'nap', 'nav': 'nv', 'nci': 'nci',
    'nds': 'nds', 'nep': 'ne', 'new': 'new', 'nhg': 'nhg', 'nhn': 'nhn', 'nhx': 'nhx', 'nmy': 'nmy', 'non': 'non',
    'nrf': 'nrf', 'nya': 'ny', 'oci': 'oc', 'ofs': 'ofs', 'okm': 'okm', 'olo': 'olo', 'osp': 'osp', 'osx': 'osx',
    'ota': 'ota', 'pan': 'pa', 'pbv': 'pbv', 'pcc': 'pcc', 'pdc': 'pdc', 'phl': 'phl', 'pjt': 'pjt', 'pms': 'pms',
    'pox': 'pox', 'ppl': 'ppl', 'rgn': 'rgn', 'rum': 'ro', 'rup': 'rup', 'sah': 'sah', 'sce': 'sce', 'scn': 'scn',
    'sco': 'sco', 'sga': 'sga', 'shn': 'shn', 'sid': 'sid', 'srd': 'sc', 'srn': 'srn', 'stq': 'stq', 'syl': 'syl',
    'tby': 'tby', 'tel': 'te', 'tgk': 'tg', 'tib': 'bo', 'ton': 'to', 'tpw': 'tpw', 'twf': 'twf', 'tyv': 'tyv',
    'tzm': 'tzm', 'urk': 'urk', 'vol': 'vo', 'wau': 'wau', 'wiy': 'wiy', 'wlm': 'wlm', 'xho': 'xh', 'ybi': 'ybi',
    'ycl': 'ycl', 'yid': 'yi', 'yux': 'yux', 'zha': 'za', 'zom': 'zom', 'zul': 'zu', 'zza': 'zza',
}

# Languages never trained on, spread over scripts and families; each script is one the training data has.
HELDOUT = {
    'valid': ['fy', 'pms', 'mak', 'tyv', 'ks'],
    'test': ['dsb', 'kmr', 'ilo', 'ast', 'kpv', 'tg', 'ary', 'new', 'yi', 'urk'],
}

# Varieties that share spellings: a word held out in one is removed from the train of the others.
# (When ary is held out whole, its words stay in the others' train, and the report counts them.)
FAMILIES = [{'ar', 'acw', 'afb', 'ajp', 'ary', 'arz', 'ayl'}]


def h(lang, word):
    """A stable number in [0, 1) per (language, word)."""
    return int.from_bytes(hashlib.sha1(f'{lang}\t{word}'.encode('utf-8')).digest()[:6], 'big') / 2 ** 48


def has_han(word):
    return any('CJK' in unicodedata.name(c, '') or c in '々〆ヶ' for c in word)


def label_gold(ipa):
    """IPA string -> (ph, stress, length, tone) on gold tokens, or (None, reason)."""
    d = decompose_ipa(ipa)
    ph, st, ln, tn = [], [], [], []
    for seg, s, l, t in zip(d['segments'], d['stress'], d['length'], d['tone']):
        mapped = PI.map_phoneme(seg)
        if mapped == [PI.UNK]:
            return None, seg
        if t and normalize_tone(t) not in TONE_INDEX:
            return None, 'tone ' + normalize_tone(t)
        for m in mapped:
            ph.append(m)
            st.append(s)
            ln.append(l)
            tn.append(TONE_INDEX[normalize_tone(t)] if t else 0)
    return ((ph, st, ln, tn), None) if ph else (None, 'empty')


def read_wikipron(path, lang):
    """One file -> ({word: [variant, ...]}, counters, sounds that had no token)."""
    words, c, bad = defaultdict(list), Counter(), Counter()
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) != 2:
                continue
            word = TN.normalize_word(parts[0].strip(), lang)
            if not word or TN.has_digit(word) or has_han(word):
                c['drop_word'] += 1
                continue
            for ipa in parts[1].split('~'):
                c['variants'] += 1
                lab, why = label_gold(ipa.strip())
                if lab is None:
                    c['drop_no_token'] += 1
                    bad[why] += 1
                elif label_gold(render_ipa(*lab))[0] != lab:
                    c['drop_roundtrip'] += 1
                elif junk_reason(word, lab[0], 'abjad' if _abjad(word) else 'fallback'):
                    c['drop_junk'] += 1
                elif lab not in words[word]:
                    words[word].append(lab)
    return {w: v for w, v in words.items() if v}, c, bad


def _abjad(word):
    return unicodedata.name(word[0], '').split(' ')[0] in ('ARABIC', 'HEBREW', 'SYRIAC')


def wikipron_files(prefix):
    """The file to use per script: broad, or narrow if it has over 1.3 times the rows."""
    by = defaultdict(dict)
    for f in os.listdir(WIKIPRON_DIR):
        p = f[:-4].split('_')
        if f.endswith('.tsv') and p[0] == prefix and p[-1] in ('broad', 'narrow'):
            with open(os.path.join(WIKIPRON_DIR, f), encoding='utf-8') as fh:
                by['_'.join(p[1:-1])][p[-1]] = (f, sum(1 for _ in fh))
    out = []
    for kinds in by.values():
        b, n = kinds.get('broad', (None, 0)), kinds.get('narrow', (None, 0))
        out.append(b[0] if b[0] and n[1] <= 1.3 * b[1] else n[0])
    return sorted(out)


def copy_group(group, out, max_rows, eval_words, counts):
    """One language group's splits -> out[split][lang], rows as text."""
    for split in ('train', 'espeak', 'valid', 'test'):
        d = os.path.join(PRE, group, split)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            lang = fn[:-4]
            if lang in FROM_WIKIPRON:
                continue
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                next(f)
                rows = [l for l in f if not (group == 'japanese' and has_han(l.split('\t', 1)[0]))]
            words = {l.split('\t', 1)[0] for l in rows}
            if split in ('train', 'espeak'):
                keep = min(1.0, max_rows / max(1, len(rows)))
            else:
                keep = min(1.0, eval_words / max(1, len(words)))
            if keep < 1:
                rows = [l for l in rows if h(lang, l.split('\t', 1)[0]) < keep]
            if rows:
                out[split][lang] = rows
                counts[lang][split] = len(rows)


def to_rows(words):
    return ['%s\t%s\t%s\n' % (w, ' '.join(v[0]), '\t'.join(' '.join(map(str, x)) for x in v[1:]))
            for w in sorted(words) for v in words[w]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--max-rows', type=int, default=150_000, help='per group language and source, train')
    ap.add_argument('--eval-words', type=int, default=200, help='per group language, valid and test each')
    ap.add_argument('--all', action='store_true', help='hold no language out')
    a = ap.parse_args()
    name = 'fallback_all' if a.all else 'fallback'
    OUT = os.path.join(PRE, name)
    heldout = {} if a.all else HELDOUT
    held_langs = [l for ls in heldout.values() for l in ls]
    groups = sorted(g for g in os.listdir(PRE) if os.path.isdir(os.path.join(PRE, g)) and g not in SKIP_GROUPS)
    if LGI.gold_fingerprint() != LGI.load()['gold']['fingerprint']:
        raise SystemExit('stale inventory')
    out = {s: {} for s in ('train', 'espeak', 'valid', 'test')}
    counts, group_of, espeak_only = defaultdict(dict), {}, set()
    for g in groups:
        with open(os.path.join(PRE, g, 'meta.json'), encoding='utf-8') as f:
            m = json.load(f)
        if m['gold_fingerprint'] != LGI.gold_fingerprint() or m['tone_vocab'] != list(TONE_VOCAB):
            raise SystemExit(f'{g}: preprocessed against another inventory')
        group_of.update({l: g for l in m['langs'] if l not in FROM_WIKIPRON})
        espeak_only.update(m.get('espeak_only_langs', []))
        copy_group(g, out, a.max_rows, a.eval_words, counts)

    report, new = [], {}
    for prefix, lang in WIKIPRON.items():
        if lang in group_of:
            raise SystemExit(f'{prefix}: {lang} has a group model')
        words, c, bad, files = {}, Counter(), Counter(), wikipron_files(prefix)
        for f in files:
            w, c1, b1 = read_wikipron(os.path.join(WIKIPRON_DIR, f), lang)
            for k, v in w.items():
                words.setdefault(k, v)
            c += c1
            bad += b1
        role = 'train' if lang not in held_langs else 'heldout ' + next(k for k, v in heldout.items() if lang in v)
        if len(words) < MIN_WORDS:
            if lang in held_langs:
                raise SystemExit(f'held-out {lang}: only {len(words)} words')
            role = 'left out (too few)'
        else:
            new[lang] = words
        report.append((lang, role, ' '.join(files), len(words), c, bad))

    for lang in new:
        own_readings.apply({'all': new}, lang, lambda word, ipa: label_gold(ipa), add_to='all')
    splits = {s: {} for s in ('train', 'valid', 'test')}
    for lang, words in new.items():
        if lang in held_langs:
            splits['valid' if lang in heldout['valid'] else 'test'][lang] = words
            continue
        share = min(0.1, 300 / len(words))               # valid and test: 10% each, at most about 300 words
        for w, v in words.items():
            x = h(lang, w)
            s = 'valid' if x < share else 'test' if x < 2 * share else 'train'
            splits[s].setdefault(lang, {})[w] = v
    for fam in FAMILIES:
        fam = fam - set(held_langs)
        for l in fam:
            held = set().union(*(splits[s].get(m, {}) for s in ('valid', 'test') for m in fam if m != l))
            for w in held & set(splits['train'].get(l, {})):
                del splits['train'][l][w]
    for s in splits:
        for lang, words in splits[s].items():
            out[s][lang] = to_rows(words)
            counts[lang][s] = len(out[s][lang])

    leaked = [l for l in held_langs if l in out['train'] or l in out['espeak']]
    assert not leaked, leaked
    chars = Counter()
    for s in out:
        d = os.path.join(OUT, s)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for lang, rows in out[s].items():
            with open(os.path.join(d, lang + '.tsv'), 'w', encoding='utf-8') as f:
                f.write('word\tph\tstress\tlength\ttone\n')
                f.writelines(rows)
            if s in ('train', 'espeak'):
                for l in rows:
                    chars.update(l.split('\t', 1)[0])
    with open(os.path.join(OUT, 'chars.tsv'), 'w', encoding='utf-8') as f:
        f.write('char\tcodepoint\tcategory\tcount\n')
        for ch, n in chars.most_common():
            f.write(f'{ch}\tU+{ord(ch):04X}\t{unicodedata.category(ch)}\t{n}\n')
    trained = sorted(set(out['train']) | set(out['espeak']))
    meta = {'lang_group': name, 'tokens': list(PI.TOKENS), 'n_tokens': PI.N_TOKENS,
            'gold_fingerprint': LGI.gold_fingerprint(), 'tone_vocab': list(TONE_VOCAB),
            'langs': {l: group_of.get(l, 'wikipron') for l in trained},
            'new_langs': sorted(l for l in new if l not in held_langs),
            'heldout': heldout, 'espeak_only_langs': sorted(espeak_only),
            'max_rows': a.max_rows, 'eval_words': a.eval_words,
            'wikipron_files': {r[0]: r[2].split() for r in report},
            'rows': {s: {l: len(r) for l, r in out[s].items()} for s in out}}
    with open(os.path.join(OUT, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    train_words = {l.split('\t', 1)[0] for s in ('train', 'espeak') for r in out[s].values() for l in r}
    with open(os.path.join(OUT, 'report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# fallback data\n\n{len(trained)} training languages ({len(meta["new_langs"])} new, from WikiPron), '
                f'{sum(map(len, out["train"].values())):,} dictionary rows, '
                f'{sum(map(len, out["espeak"].values())):,} eSpeak NG rows.\n\n'
                '| lang | role | file | words | variants | no token | round trip | junk | also in train of another language '
                '| missing sounds |\n|---|---|---|---:|---:|---:|---:|---:|---:|---|\n')
        for lang, role, files, n, c, bad in report:
            seen = sum(w in train_words for w in new.get(lang, ())) if role.startswith('held') else ''
            f.write(f'| {lang} | {role} | {files} | {n:,} | {c["variants"]:,} | {c["drop_no_token"]} | '
                    f'{c["drop_roundtrip"]} | {c["drop_junk"]} | {seen} | '
                    f'{" ".join(k for k, _ in bad.most_common(6)).replace("|", "")} |\n')
    print(f'{len(trained)} training languages, {len(meta["new_langs"])} new; rows',
          {s: sum(map(len, r.values())) for s, r in out.items()}, '->', OUT)


if __name__ == '__main__':
    main()
