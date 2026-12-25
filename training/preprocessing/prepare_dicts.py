"""Dictionaries -> per-language-group training data in local tokens.

    python training/preprocessing/prepare_dicts.py --lang-group latin

Reads data/{train,dev,test}/<tag>.tsv (word TAB ipa[,ipa...]) and writes
tmp/preprocessed/<lang_group>/:

    <split>/<bcp47>.tsv   one row per pronunciation variant:
                          word  ph  stress  length  tone
                          ph is the local tokens, space separated; the other
                          three are one integer per token
    meta.json             token list, gold fingerprint, splits, settings
    chars.tsv             input characters and their counts (train and espeak)
    report.md             per language: rows in, kept, dropped and why
    espeak/<bcp47>.tsv    with --espeak: eSpeak NG rows (espeak_generate.py),
                          same format, a separate training source. Words that
                          are in the language's dictionary (any split) are
                          left out: the dictionary wins, and valid/dev/test
                          stay free of eSpeak copies.

Splits: train, dev, test come from data/ (the CharsiuG2P split). `valid` is
carved out of train: --valid-per-lang words per language but at most
--valid-frac of its train words, chosen by a hash of the word so it is the
same on every run. dev and test words are removed from
train and valid.

Each IPA string goes through the same path as at inference:
decompose_ipa -> map_phoneme -> gold_to_local, and the per-phoneme layers are
expanded onto the local tokens (LGI.expand). So a row is exactly the label BFA
would get from that IPA. Every variant is also rendered back to IPA from its
tokens and run through the path again; the result must be the same row
(`render_ipa`). That is what lets a model emit local tokens instead of IPA.

A variant is dropped if any token is <unk> (a phoneme outside the language
group's list, or with no gold mapping) or a special token, or if it is empty.
Words go through text_normalization.normalize_word (lowercase, NFC, the
dictionary's spelling of Arabic-script letters), as at inference; variants of
words that become the same are merged. Words with digits are dropped:
at inference text_normalization reads numbers out before the model.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from zerzabar import lang_codes as LC                      # noqa: E402
from zerzabar import lang_group_inventory as LGI           # noqa: E402
from zerzabar import phoneme_inventory_gold as PI          # noqa: E402
from zerzabar import text_normalization as TN              # noqa: E402
from training.preprocessing import arabic, label_rules, own_readings    # noqa: E402
from zerzabar.vocab import render_ipa as _render               # noqa: E402
from zerzabar.ipa import (decompose_ipa, normalize_tone,   # noqa: E402
                                   TONE_INDEX, TONE_VOCAB)

SPLITS = ('train', 'dev', 'test')
SPECIALS = set(PI.SPECIAL_TOKENS)
CHAO = {'5': '˥', '4': '˦', '3': '˧', '2': '˨', '1': '˩'}


GREEK_TAGS = {'gre', 'grc'}
_FINAL_SIGMA = re.compile(r'σ(?=$|[^\w])')


def normalize_word(word, tag):
    """text_normalization.normalize_word, plus a dictionary fix: the Greek
    dictionaries write a word-final sigma as σ, while text (and Python's
    lowercasing of Σ) has ς there, so σ -> ς at the end of a word."""
    word = TN.normalize_word(word, tag)
    if tag in GREEK_TAGS and 'σ' in word:
        word = _FINAL_SIGMA.sub('ς', word)
    return word


def tags_of_group(data_dir, lang_group):
    """{tag: bcp47} for every dictionary in data/train of this language group."""
    out = {}
    for f in sorted(os.listdir(os.path.join(data_dir, 'train'))):
        if not f.endswith('.tsv'):
            continue
        tag = f[:-4]
        bcp = LC.tag_to_bcp47(tag)
        if LC.lang_group(bcp) == lang_group and not LC.is_excluded(bcp):
            out[tag] = bcp
    return out


def label(ipa, tag, lang_group, keep_unk=False):
    """IPA string -> (ph, stress, length, tone) on local tokens, or (None, reason).

    With `keep_unk` a phoneme with no local token becomes '<unk>' instead of
    rejecting the string (for scoring a model's output)."""
    rec = LGI.inventory(lang_group)
    toks, table = rec['tokens'], rec['gold_to_local']
    d = decompose_ipa(ipa, lang=tag)
    ph, st, ln, tn = [], [], [], []
    for seg, s, l, t in zip(d['segments'], d['stress'], d['length'], d['tone']):
        mapped = PI.map_phoneme(seg)
        if mapped == [PI.UNK]:
            if keep_unk:
                ph.append(PI.UNK); st.append(s); ln.append(l); tn.append(0)
                continue
            return None, ('no_gold', seg)
        ti = TONE_INDEX.get(normalize_tone(t), 0) if t else 0
        for m in mapped:
            loc = toks[table[PI.TOKEN_INDEX[m]]]
            if loc in SPECIALS and keep_unk:
                loc = PI.UNK
            elif loc in SPECIALS:
                return None, ('unk_local' if loc == PI.UNK else 'special', seg)
            ph.append(loc)
            st.append(s)
            ln.append(l)
            tn.append(ti)
    if not ph:
        return None, ('empty', '')
    return (ph, st, ln, tn), None


def render_ipa(ph, st, ln, tn):
    """Local tokens and layers -> an IPA string that labels back to the same
    (zerzabar.vocab.render_ipa, the runtime's own rendering)."""
    return _render(ph, st, ln, [''.join(CHAO.get(c, '') for c in TONE_VOCAB[t]) for t in tn])


# Entries that are not a reading of the word (dropped from every split):
#  - letter names of a lone letter in the abjad group (ܢ nun, ج ɟim); in latin a
#    lone letter is read by its name ("g" dʒi), so those stay;
#  - labels much longer than the word: more than 3 phones per letter + 2. These
#    are eSpeak NG spelling out letters it does not know (آوٴ aoletəcʰehsatcar),
#    corrupted rows (attaché ʔataxɕɔŋʃɔŋ...) and abbreviations read letter by
#    letter (bmw).
LETTER_NAME_GROUPS = {'abjad'}


# Phones per written character above which a label is junk: 3 for alphabets and
# abjads; a Chinese or Japanese character is a whole syllable (tɕʰjɑʊ: 5 phones).
PHONES_PER_LETTER = {'cjk': 6, 'japanese': 6}


def junk_reason(word, ph, lang_group):
    n_letters = len(word.replace(' ', ''))
    if lang_group in LETTER_NAME_GROUPS and n_letters == 1 and len(ph) >= 3:
        return 'letter_name'
    if len(ph) > PHONES_PER_LETTER.get(lang_group, 3) * n_letters + 2:
        return 'too_long'
    return None


# Languages whose dictionary lists a lone letter's abbreviations as readings: Wiktionary's Russian к is конь
# (the chess knight), с сентябрь, д деци-, next to the prepositions к k and с s. The data/ split is shuffled, so
# either can come first, and the runtime reads the first. Readings of 3 phones or more are dropped where a
# shorter one remains (г has only гекто-, which stays). Not for languages with longer letter names (it k kappa).
LETTER_ABBREVIATION_LANGS = {'ru'}


def drop_letter_abbreviations(words):
    """Remove them from {word: [variant, ...]}, in place. -> number of variants dropped."""
    n = 0
    for w, vs in words.items():
        if len(w) == 1:
            short = [v for v in vs if len(v[0]) <= 2]
            if short:
                n += len(vs) - len(short)
                words[w] = short
    return n


# Extra pronunciation sources per language (BCP 47), applied in order. Only words
# the language's dictionary (any split) and earlier extra sources do not have are
# added, and only to train; valid, dev and test stay the dictionary's. A variant is
# kept only if every token is one the dictionary itself uses at least
# `min_token_count` times: WikiPron's Persian mixes Iranian readings with Dari and
# Classical ones (ʊ, a, ɔ), and this keeps the Iranian ones.
# Licenses: sources/DICT_LICENSES.tsv, tag `license_tag`. A source with
# ship=False is trained on but its words are listed in no_ship.tsv, which
# training/lexicon.py keeps out of the lookup table in model files (GPL data).
EXTRA_SOURCES = {
    'ar': [
        {'name': 'private', 'path': arabic.PRIVATE, 'format': 'arabic_private', 'tag': 'ara',
         'min_token_count': 100, 'ship': False, 'license_tag': 'extra:ar:private'},
    ],
    'fa': [
        {'name': 'kaamel', 'path': 'sources/kaamel/KaamelDict.csv', 'format': 'kaamel', 'tag': 'fas',
         'min_token_count': 100, 'ship': False, 'license_tag': 'extra:fa:kaamel'},
        {'name': 'wikipron', 'path': 'sources/wikipron/per_arab_broad.tsv', 'format': 'wikipron', 'tag': 'fas',
         'min_token_count': 100, 'ship': True, 'license_tag': 'extra:fa'},
    ],
}

# KaamelDict symbols -> IPA in our Persian dictionary's style (ipa-dict fa: ɒː æ ɢ ɾ).
KAAMEL_IPA = {'A': 'ɒː', 'a': 'æ', 'i': 'iː', 'u': 'uː', 'o': 'o', 'e': 'e', 'q': 'ɢ', 'r': 'ɾ',
              'y': 'j', 'j': 'd͡ʒ', 'C': 't͡ʃ', 'S': 'ʃ', 'Z': 'ʒ', '?': 'ʔ', 'g': 'ɡ'}


def kaamel_ipa(word, phones):
    """One KaamelDict pronunciation (tuple of symbols, ' ' between words) -> IPA.
    KaamelDict writes ʔ before every vowel-initial word; our dictionary writes it
    only for ع, so it is dropped where the written word starts with ا or آ."""
    parts = ''.join(KAAMEL_IPA.get(c, c) for c in phones).split(' ')
    written = word.split(' ')
    if len(parts) == len(written):
        parts = [p[1:] if p.startswith('ʔ') and w[:1] in 'اآ' else p for p, w in zip(parts, written)]
    return ' '.join(p for p in parts if p)


def _read_pairs(path, fmt, tag):
    """-> (normalized word, ipa string) pairs."""
    if fmt == 'wikipron':                       # word TAB phones, alternatives joined by ' ~ '
        with open(path, encoding='utf-8') as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) != 2:
                    continue
                word = normalize_word(parts[0].strip(), tag)
                for ipa in parts[1].split('~'):
                    yield word, ipa.strip()
    elif fmt == 'kaamel':                       # CSV: grapheme, phoneme = "[('a', 'b'), ...]", ...
        import ast
        import csv
        with open(path, encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                word = normalize_word(r['grapheme'].strip(), tag)
                for phones in ast.literal_eval(r['phoneme']):
                    yield word, kaamel_ipa(word, phones)
    elif fmt == 'arabic_private':               # word TAB /ipa/, /ipa/, ... already in WikiPron's notation
        arabic.private_dict()
        with open(path, encoding='utf-8') as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) != 2:
                    continue
                word = normalize_word(parts[0].strip(), tag)
                for ipa in arabic.private_variants(parts[1]):
                    yield word, ipa
    else:
        raise ValueError(fmt)


def read_extra(path, tag, lang_group, fmt='wikipron'):
    """An extra source -> {word: [variant, ...]} and its counters."""
    words = defaultdict(list)
    c = Counter()
    for word, ipa in _read_pairs(path, fmt, tag):
        if not word or TN.has_digit(word):
            continue
        c['variants_in'] += 1
        lab, why = label(label_rules.fix_ipa(word, ipa, tag), tag, lang_group)
        if lab is None:
            c['drop_' + why[0]] += 1
            continue
        lab = label_rules.apply(word, lab, tag)
        if junk_reason(word, lab[0], lang_group):
            c['drop_junk'] += 1
            continue
        if lab not in words[word]:
            words[word].append(lab)
    return dict(words), c


SIBLING_ALIAS = {'sr': 'hbs'}      # base language subtags that are one language
SIBLING_MIN_PHONES = 5


def sibling_family(bcp):
    base = bcp.split('-')[0]
    return SIBLING_ALIAS.get(base, base)


def remove_sibling_leaks(splits_out, counts):
    """Remove from each language's train the words held out by its siblings. -> {lang: removed}."""
    fams = defaultdict(list)
    for bcp in splits_out['train']:
        fams[sibling_family(bcp)].append(bcp)
    removed = {}
    for members in fams.values():
        if len(members) < 2:
            continue
        held_w, held_ph = {}, {}
        for a in members:
            ws, phs = set(), set()
            for sp in ('valid', 'dev', 'test'):
                for w, vs in splits_out[sp].get(a, {}).items():
                    ws.add(w)
                    phs.update(tuple(v[0]) for v in vs if len(v[0]) >= SIBLING_MIN_PHONES)
            held_w[a], held_ph[a] = ws, phs
        for b in members:
            others_w = set().union(*(held_w[a] for a in members if a != b))
            others_ph = set().union(*(held_ph[a] for a in members if a != b))
            train = splits_out['train'][b]
            drop = [w for w, vs in train.items()
                    if w in others_w or any(tuple(v[0]) in others_ph for v in vs)]
            for w in drop:
                del train[w]
            counts[b]['sibling_leak_removed'] = len(drop)
            removed[b] = len(drop)
    return removed


def process_file(args):
    """One dictionary file -> {word: [variant, ...]} and its counters."""
    path, tag, lang_group = args
    words = defaultdict(list)
    c = Counter()
    bad = Counter()
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            c['rows'] += 1
            parts = line.split('\t')
            if len(parts) != 2:
                c['malformed'] += 1
                continue
            word = normalize_word(parts[0].strip(), tag)
            if not word:
                c['malformed'] += 1
                continue
            if TN.has_digit(word):
                # Read out by text_normalization before the model sees it.
                c['drop_digits'] += 1
                continue
            for ipa in parts[1].split(','):
                ipa = ipa.strip()
                if not ipa:
                    continue
                c['variants_in'] += 1
                lab, why = label(label_rules.fix_ipa(word, ipa, tag), tag, lang_group)
                if lab is None:
                    c['drop_' + why[0]] += 1
                    bad[why[1]] += 1
                    continue
                lab = label_rules.apply(word, lab, tag)
                if label(render_ipa(*lab), tag, lang_group)[0] != lab:
                    c['drop_roundtrip'] += 1
                    bad['roundtrip:' + ipa] += 1
                    continue
                junk = junk_reason(word, lab[0], lang_group)
                if junk:
                    c['drop_' + junk] += 1
                    bad[junk + ':' + word] += 1
                    continue
                key = tuple(map(tuple, lab))
                if key in (tuple(map(tuple, v)) for v in words[word]):
                    c['dup_variant'] += 1
                    continue
                words[word].append(lab)
    return dict(words), c, bad


def _group_of(bcp):
    try:
        return LC.lang_group(bcp)
    except LC.UnsupportedLanguageError:
        return None


def in_valid(bcp, word, per_mille):
    h = hashlib.sha1(f'{bcp}\t{word}'.encode('utf-8')).digest()
    return int.from_bytes(h[:4], 'big') % 1000 < per_mille


def write_split(path, words):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('word\tph\tstress\tlength\ttone\n')
        for w in sorted(words):
            for ph, st, ln, tn in words[w]:
                f.write('%s\t%s\t%s\t%s\t%s\n' % (
                    w, ' '.join(ph), ' '.join(map(str, st)),
                    ' '.join(map(str, ln)), ' '.join(map(str, tn))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', default='latin')
    ap.add_argument('--data', default=os.path.join(REPO, 'data'))
    ap.add_argument('--out', default=os.path.join(REPO, 'tmp', 'preprocessed'))
    ap.add_argument('--valid-per-lang', type=int, default=1000,
                    help='at most this many words per language carved out of train for validation')
    ap.add_argument('--valid-frac', type=float, default=0.1,
                    help='and at most this fraction of the language\'s train words')
    ap.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument('--test-per-lang', type=int, default=500,
                    help='test words of a language that has eSpeak rows and no dictionary')
    ap.add_argument('--espeak', default=os.path.join(REPO, 'tmp', 'espeak_gen'),
                    help='espeak_generate.py output to add as the espeak source ("" to skip)')
    args = ap.parse_args()

    t0 = time.time()
    lg = args.lang_group
    LGI.load()                                   # fingerprint check before any work
    tags = tags_of_group(args.data, lg)
    if not tags:
        sys.exit(f'no dictionaries for language group {lg!r}')
    out_dir = os.path.join(args.out, lg)

    jobs = [(os.path.join(args.data, s, t + '.tsv'), t, lg)
            for s in SPLITS for t in tags
            if os.path.exists(os.path.join(args.data, s, t + '.tsv'))]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))      # big files first
    with ProcessPoolExecutor(args.workers) as ex:
        results = dict(zip([(j[0], j[1]) for j in jobs], ex.map(process_file, jobs)))

    # Merge per BCP 47 code and split (ice + isl -> is, slk + slo -> sk).
    data = {s: defaultdict(dict) for s in SPLITS}
    counts = defaultdict(Counter)                # bcp -> counters (all splits)
    bad = defaultdict(Counter)
    for (path, tag), (words, c, b) in results.items():
        split = os.path.basename(os.path.dirname(path))
        bcp = tags[tag]
        counts[bcp].update({f'{split}_{k}': v for k, v in c.items()})
        bad[bcp].update(b)
        dst = data[split][bcp]
        for w, vs in words.items():
            have = dst.setdefault(w, [])
            for v in vs:
                if v not in have:
                    have.append(v)

    for bcp in LETTER_ABBREVIATION_LANGS & set(counts):
        counts[bcp]['drop_letter_abbreviation'] = sum(drop_letter_abbreviations(data[s][bcp]) for s in SPLITS)

    # Hold-out: dev/test words leave train; valid is carved out of the rest.
    char_counts = Counter()        # train words, then espeak words below
    splits_out = {'train': {}, 'valid': {}, 'dev': {}, 'test': {}}
    for bcp in sorted(counts):
        train = data['train'][bcp]
        held = set(data['dev'][bcp]) | set(data['test'][bcp])
        leak = held & set(train)
        counts[bcp]['train_leak_removed'] = len(leak)
        for w in leak:
            del train[w]
        n = len(train)
        n_valid = min(args.valid_per_lang, int(n * args.valid_frac))
        per_mille = min(1000, -(-n_valid * 1000 // n)) if n else 0
        valid = {w: v for w, v in train.items() if in_valid(bcp, w, per_mille)}
        valid = dict(sorted(valid.items(),
                            key=lambda kv: hashlib.sha1(kv[0].encode()).digest())
                     [:n_valid])
        for w in valid:
            del train[w]
        splits_out['train'][bcp] = train
        splits_out['valid'][bcp] = valid
        splits_out['dev'][bcp] = data['dev'][bcp]
        splits_out['test'][bcp] = data['test'][bcp]
        for w in train:
            char_counts.update(w)

    # Extra sources: new words only, to train only, in the dictionary's style.
    extra_counts, no_ship = {}, []
    for bcp, sources in EXTRA_SOURCES.items():
        if bcp not in counts:
            continue
        tok = Counter()
        for sp in ('train', 'valid', 'dev', 'test'):
            for vs in splits_out[sp][bcp].values():
                for v in vs:
                    tok.update(v[0])
        have = set().union(*(splits_out[sp][bcp] for sp in ('train', 'valid', 'dev', 'test')))
        for ex in sources:
            words, c = read_extra(os.path.join(REPO, ex['path']), ex['tag'], lg, ex['format'])
            allowed = {t for t, n in tok.items() if n >= ex['min_token_count']}
            added = 0
            for w, vs in words.items():
                if w in have:
                    c['in_dict'] += 1
                    continue
                keep = [v for v in vs if set(v[0]) <= allowed]
                c['drop_style'] += len(vs) - len(keep)
                if keep:
                    splits_out['train'][bcp][w] = keep
                    have.add(w)
                    char_counts.update(w)
                    added += 1
                    if not ex['ship']:
                        no_ship.append((bcp, w, ex['name']))
            c['words_added'] = added
            extra_counts[(bcp, ex['name'])] = c
            counts[bcp].update({f'extra_{k}': v for k, v in c.items()})

    # Siblings: variants of one language (es, es-419, es-MX; zh, zh-Hant; sr and
    # hbs, ...) come as separate dictionaries with separate splits, so a word held
    # out in one (valid, dev, test) is often a training word of another, with the
    # same reading. Such words leave every sibling's train. Same word = same
    # spelling, or (other script: zh-Hant, hbs-Cyrl) the same reading of at least
    # SIBLING_MIN_PHONES phones, which keeps short homophones.
    sibling_leak = remove_sibling_leaks(splits_out, counts)

    # eSpeak NG rows: labelled like the dictionaries, minus dictionary words.
    # A language with eSpeak rows and no dictionary (lang_codes.MODEL_ONLY_ISO:
    # Pashto) takes its valid and test from them: --test-per-lang words for
    # test, valid as for a dictionary, the rest to espeak/.
    espeak_out = {}
    model_only = sorted(
        f[:-4] for f in (os.listdir(args.espeak) if args.espeak and os.path.isdir(args.espeak) else [])
        if f.endswith('.tsv') and f[:-4] not in counts and _group_of(f[:-4]) == lg)
    espeak_jobs = [(os.path.join(args.espeak, bcp + '.tsv'),
                    next((t for t in tags if tags[t] == bcp), bcp), lg)
                   for bcp in sorted(counts) + model_only
                   if args.espeak and os.path.exists(os.path.join(args.espeak, bcp + '.tsv'))]
    if espeak_jobs:
        with ProcessPoolExecutor(args.workers) as ex:
            for (path, tag, _), (words, c, b) in zip(espeak_jobs, ex.map(process_file, espeak_jobs)):
                bcp = tags.get(tag, tag)
                counts[bcp].update({f'espeak_{k}': v for k, v in c.items()})
                bad[bcp].update({'espeak:' + k: v for k, v in b.items()})
                if bcp in model_only:
                    test = {w: v for w, v in words.items()
                            if in_valid('test:' + bcp, w, min(1000, -(-args.test_per_lang * 1000
                                                                   // max(len(words), 1))))}
                    test = dict(sorted(test.items(), key=lambda kv: hashlib.sha1(kv[0].encode()).digest())
                                [:args.test_per_lang])
                    rest = {w: v for w, v in words.items() if w not in test}
                    n_valid = min(args.valid_per_lang, int(len(rest) * args.valid_frac))
                    valid = dict(sorted(rest.items(), key=lambda kv: hashlib.sha1(
                        ('valid:' + kv[0]).encode()).digest())[:n_valid])
                    splits_out['train'][bcp], splits_out['dev'][bcp] = {}, {}
                    splits_out['valid'][bcp], splits_out['test'][bcp] = valid, test
                    espeak_out[bcp] = {w: v for w, v in rest.items() if w not in valid}
                    counts[bcp]['espeak_in_dict'] = 0
                else:
                    in_dict = set().union(*(splits_out[s][bcp] for s in splits_out))
                    espeak_out[bcp] = {w: v for w, v in words.items() if w not in in_dict}
                    counts[bcp]['espeak_in_dict'] = len(words) - len(espeak_out[bcp])
                for w in espeak_out[bcp]:
                    char_counts.update(w)
        splits_out['espeak'] = espeak_out

    # Our own readings replace the dictionary's (sources/own_readings.tsv).
    tag_of = {b: t for t, b in tags.items()}
    for bcp in sorted(counts):
        counts[bcp]['own_readings'] = own_readings.apply(
            splits_out, bcp, lambda word, ipa: label(label_rules.fix_ipa(word, ipa, bcp), tag_of.get(bcp, bcp), lg),
            add_to='espeak' if bcp in model_only else 'train')

    for split, per_lang in splits_out.items():
        os.makedirs(os.path.join(out_dir, split), exist_ok=True)
        for bcp, words in per_lang.items():
            write_split(os.path.join(out_dir, split, bcp + '.tsv'), words)

    # chars.tsv: train and espeak words (the model's input vocabulary).
    with open(os.path.join(out_dir, 'no_ship.tsv'), 'w', encoding='utf-8') as f:
        f.write('lang\tword\tsource\n')            # train words not to ship in a model's lookup table
        for row in sorted(no_ship):
            f.write('\t'.join(row) + '\n')
    with open(os.path.join(out_dir, 'chars.tsv'), 'w', encoding='utf-8') as f:
        f.write('char\tcodepoint\tcategory\tcount\n')
        for ch, n in char_counts.most_common():
            f.write(f'{ch}\tU+{ord(ch):04X}\t{unicodedata.category(ch)}\t{n}\n')

    def n_words(split, bcp):
        return len(splits_out[split].get(bcp, {}))

    def n_rows(split, bcp):
        return sum(len(v) for v in splits_out[split].get(bcp, {}).values())

    rec = LGI.inventory(lg)
    meta = {
        'lang_group': lg,
        'tokens': rec['tokens'],
        'n_tokens': rec['n_tokens'],
        'gold_fingerprint': LGI.load()['gold']['fingerprint'],
        'tone_vocab': TONE_VOCAB,
        'langs': {bcp: sorted(t for t in tags if tags[t] == bcp) for bcp in sorted(counts)},
        # valid and test drawn from eSpeak NG rows, not from a dictionary
        'espeak_only_langs': model_only,
        'valid_per_lang': args.valid_per_lang,
        'valid_frac': args.valid_frac,
        'words': {s: {b: n_words(s, b) for b in sorted(counts)} for s in splits_out},
        'rows': {s: {b: n_rows(s, b) for b in sorted(counts)} for s in splits_out},
        'tokens_used': sorted({p for s in splits_out.values() for ws in s.values()
                               for vs in ws.values() for v in vs for p in v[0]}),
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    write_report(os.path.join(out_dir, 'report.md'), lg, meta, counts, bad,
                 splits_out, char_counts, extra_counts)
    tot = {s: sum(meta['words'][s].values()) for s in splits_out}
    print(f'{lg}: {len(counts)} languages, words {tot}, '
          f'{time.time() - t0:.0f}s -> {out_dir}')


def write_report(path, lg, meta, counts, bad, splits_out, char_counts, extra_counts=None):
    reasons = ['no_gold', 'unk_local', 'special', 'empty', 'roundtrip', 'letter_name', 'too_long']
    digit_rows = {b: sum(counts[b][f'{s}_drop_digits'] for s in SPLITS) for b in counts}
    lines = [f'# Preprocessed `{lg}`', '',
             f'{len(meta["tokens"])} tokens, gold fingerprint `{meta["gold_fingerprint"]}`, '
             f'{len(meta["tokens_used"])} used. Written by '
             '`training/preprocessing/prepare_dicts.py`.', '',
             'Variants in/kept are over all three source splits. `leak` = dev/test words '
             'removed from train.', '',
             '| lang | tags | variants in | dropped | ' + ' | '.join(reasons)
             + ' | leak | train words | valid | dev | test | multi-variant |',
             '|---|---|---:|---:|' + '---:|' * len(reasons) + '---:|---:|---:|---:|---:|---:|']
    for bcp in sorted(counts):
        c = counts[bcp]
        vin = sum(c[f'{s}_variants_in'] for s in SPLITS)
        drops = [sum(c[f'{s}_drop_{r}'] for s in SPLITS) for r in reasons]
        multi = sum(1 for v in splits_out['train'][bcp].values() if len(v) > 1)
        lines.append(f'| {bcp} | {" ".join(meta["langs"][bcp])} | {vin:,} | '
                     f'{sum(drops):,} ({100 * sum(drops) / max(vin, 1):.2f}%) | '
                     + ' | '.join(f'{d:,}' for d in drops)
                     + f' | {c["train_leak_removed"]:,} | {meta["words"]["train"][bcp]:,} | '
                     f'{meta["words"]["valid"][bcp]:,} | {meta["words"]["dev"][bcp]:,} | '
                     f'{meta["words"]["test"][bcp]:,} | {multi:,} |')
    sib = {b: c['sibling_leak_removed'] for b, c in sorted(counts.items()) if c.get('sibling_leak_removed')}
    if sib:
        lines += ['', '## Sibling leak removed from train', '',
                  'Words held out (valid, dev, test) by a variant of the same language (same spelling, or the '
                  'same reading of 5+ phones), removed from this language\'s train: '
                  + ', '.join(f'{b} {n:,}' for b, n in sib.items()) + '.']
    if extra_counts:
        lines += ['', '## Extra sources (`EXTRA_SOURCES`, train only, in order)', '',
                  '`style` = variants with a token the dictionary uses fewer than `min_token_count` times '
                  '(another dialect); `in dict` = words the dictionary or an earlier source has, left out; '
                  '`shipped` = whether its words may go into a model file\'s lookup table (`no_ship.tsv`).', '',
                  '| lang | source | variants in | not labelled | junk | style | in dict | words added | shipped |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---|']
        for (bcp, name), c in sorted(extra_counts.items(), key=lambda x: x[0][0]):
            ex = next(e for e in EXTRA_SOURCES[bcp] if e['name'] == name)
            nl = sum(v for k, v in c.items() if k.startswith('drop_') and k not in ('drop_junk', 'drop_style'))
            lines.append(f'| {bcp} | `{ex["path"]}` | {c["variants_in"]:,} | {nl:,} | {c["drop_junk"]:,} | '
                         f'{c["drop_style"]:,} | {c["in_dict"]:,} | {c["words_added"]:,} | '
                         f'{"yes" if ex["ship"] else "no"} |')
    if 'espeak' in splits_out:
        lines += ['', '## eSpeak NG source (`espeak/`)', '',
                  'Rows of `espeak_generate.py`, labelled like the dictionaries. `in dict` = words the '
                  'language\'s dictionary already has (any split), left out.', '',
                  '| lang | rows in | dropped | in dict | words kept |', '|---|---:|---:|---:|---:|']
        for bcp in sorted(splits_out['espeak']):
            c = counts[bcp]
            dropped = sum(v for k, v in c.items() if k.startswith('espeak_drop_'))
            lines.append(f'| {bcp} | {c["espeak_variants_in"]:,} | {dropped:,} | '
                         f'{c["espeak_in_dict"]:,} | {len(splits_out["espeak"][bcp]):,} |')
    lines += ['', 'Dictionary words with digits, dropped (rows): '
              + (', '.join(f'{b} {n}' for b, n in sorted(digit_rows.items()) if n) or 'none'),
              '', '## Most frequent dropped segments per language', '']
    for bcp in sorted(bad):
        top = ', '.join(f'`{s}` {n}' for s, n in bad[bcp].most_common(12))
        if top:
            lines.append(f'- **{bcp}**: {top}')
    lines += ['', '## Input characters (train)', '',
              f'{len(char_counts)} distinct. Rarest 40: '
              + ' '.join(f'`{ch}`({n})' for ch, n in char_counts.most_common()[-40:]), '']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
