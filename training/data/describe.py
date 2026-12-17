"""Write training/docs/<lang_group>.md: the final state of a group's training data.

    python -m training.data.describe --lang-group latin abjad

Everything is read from the data, so rerun this after preprocessing, the
vocabulary or the sampling defaults change: tmp/preprocessed/<g>/{meta.json,
vocab.json, report.md}, tmp/espeak_gen/meta.json, tmp/baseline/<g>/report.md
(CharsiuG2P scores, if run), sources/DICT_LICENSES.tsv and
training.data.dataset.TrainBatches (sampling shares with its defaults).
Group notes that need a person's judgment are in NOTES below.
"""
import argparse
import csv
import datetime
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from training.data.vocab import PRE, load as load_vocab          # noqa: E402
from training.data.dataset import TrainBatches                    # noqa: E402

DOCS = os.path.join(REPO, 'training', 'docs')

NOTES = {
    'latin': [
        'es and es-MX are nearly the same dictionary (1,548 of 594k lines differ); with es-419 they share one '
        'sampling weight.',
        'The "dictionaries" of af, arg, az, bs, et, eu, ia, id, lb, mi, mt, pap, sk, sq, tk, tr and uz are themselves eSpeak NG output '
        '(origin column): for them `<src:dict>` and `<src:espeak>` rows come from the same kind of generator, an '
        'older eSpeak NG for the dictionary, the pinned one for the new words.',
        'CharsiuG2P scores low on sv (32%), da, en, pt and others even on words from its own training split: these '
        'dictionaries differ from the ones it was trained on. Compare the new model per language, not on the average.',
        'About 4,300 entries are several words (Welsh, Esperanto phrases); kept.',
        'Regional variants (es/es-419/es-MX, fr/fr-CA, pt/pt-BR, la/la-eccl, cy/cy-sw) had separate splits: words '
        'held out by one variant are now removed from every variant\'s train (sibling leak fix).',
    ],
    'abjad': [
        'Pashto (ps) has no dictionary: all its rows are eSpeak NG output from the `ps_list` lexicon (GPL-3.0-or-later), '
        'relabelled (`r̥ l̥ ɽ -> r l r`, `d͡z t͡s -> d z, t s`). Its valid and test words are drawn from those rows, so '
        'its scores measure agreement with eSpeak NG, not accuracy against a human lexicon. It is the only language '
        'whose inference tag is `<src:espeak>`.',
        'Pashto `څ` occurs in only 27 words of the lexicon: the model will rarely see it.',
        'ur, sd and ug dictionaries are themselves eSpeak NG output (origin column); fa and syc are Wiktionary.',
        'fa and ur errors are mostly short vowels, which the script does not write; syc has 1,680 training words.',
        'Punjabi in Shahmukhi (pnb) and Saraiki (skr) are registered in this group but have no pronunciation data and '
        'no language tag; their Leipzig text is kept in tmp/leipzig/ for testing later.',
        'About 2,100 entries are several words (Persian compound verbs such as آب گرفتن); kept.',
        'Persian train also has 108k words from KaamelDict (GPL; train only, never in a model file\'s lookup table).',
        'Arabic: the dictionary (valid, test, lookup table) is WikiPron; nearly all training words come from a private '
        'dictionary, rewritten to WikiPron\'s notation (`training/preprocessing/arabic.py`) and never in a model '
        'file\'s lookup table.',
    ],
    'cjk': [
        'zh (Simplified) and zh-Hant (Traditional) are one Mandarin dictionary in two scripts; words held out by one '
        'are removed from the other\'s train (same spelling, or the same reading of 5+ phones). Single characters '
        'written differently in the two scripts can still be in both.',
        'The input vocabulary keeps characters seen at least twice (vocab --min-char-count 2): 22,945 characters.',
        'Cantonese loses 3.65% of its variants to a round-trip quirk (a tone mark before a syllable-final p/t/k).',
        'Min Nan (nan) is registered in this group but has no dictionary.',
    ],
    'cyrillic': [
        'ba, be, kk, sr and tt dictionaries are themselves eSpeak NG output (origin column): CharsiuG2P scores 100 '
        'on most of them.',
        'sr (Serbian, eSpeak NG) and hbs/hbs-Cyrl (Serbo-Croatian, Wiktionary) are treated as siblings for held-out '
        'words. hbs is written in Latin script but sits in this group.',
        'No eSpeak NG rows are added: the dictionaries are large, and the languages eSpeak NG matches already use '
        'its output.',
    ],
}


def read_licenses():
    with open(os.path.join(REPO, 'sources', 'DICT_LICENSES.tsv'), encoding='utf-8') as f:
        return {r['tag']: r for r in csv.DictReader(f, delimiter='\t')}


def read_baseline(lang_group, split='test'):
    """{lang: (wa_ph, wa_all)} from the CharsiuG2P baseline report, if any."""
    path = os.path.join(REPO, 'tmp', 'baseline', lang_group, 'report.md')
    out = {}
    if not os.path.exists(path):
        return out
    text = open(path, encoding='utf-8').read()
    m = re.search(rf'^## {split}\n(.*?)(?=^## |\Z)', text, re.S | re.M)
    if not m:
        return out
    for line in m.group(1).splitlines():
        cells = [c.strip() for c in line.strip('|').split('|')]
        if len(cells) >= 5 and re.fullmatch(r'[a-z]{2,3}(-[A-Za-z0-9]+)?', cells[0]):
            out[cells[0]] = (cells[2], cells[4])
    return out


def short_origin(src):
    if src.startswith('eSpeak NG'):
        return 'eSpeak NG'
    if src.startswith('Wiktionary'):
        return 'Wiktionary'
    if src.startswith('ipa-dict'):
        return src.split(',')[0]
    return src.split(',')[0][:40]


def git_head():
    try:
        return subprocess.check_output(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'],
                                       text=True).strip()
    except Exception:
        return 'unknown'


def fmt(n):
    return f'{n:,}' if n else '–'


def describe(lg):
    pre = os.path.join(PRE, lg)
    meta = json.load(open(os.path.join(pre, 'meta.json'), encoding='utf-8'))
    v = load_vocab(lg)
    lic = read_licenses()
    base = read_baseline(lg)
    esp_meta = json.load(open(os.path.join(REPO, 'tmp', 'espeak_gen', 'meta.json'), encoding='utf-8'))
    tb = TrainBatches(v, verbose=False)
    share = defaultdict(float)
    esp_share = defaultdict(float)
    for (l, s), (p, _) in tb.mix().items():
        share[l] += p
        if s == 'espeak':
            esp_share[l] += p
    W, R = meta['words'], meta['rows']

    def w(split, l):
        return W.get(split, {}).get(l, 0)

    L = []
    L += [f'# Training data: `{lg}`', '',
          f'Written by `training/data/describe.py` on {datetime.date.today()} (repo at `{git_head()}` plus '
          'uncommitted work). Regenerate it rather than editing it.', '']

    tot = {s: sum(W.get(s, {}).values()) for s in ('train', 'espeak', 'valid', 'dev', 'test')}
    totr = {s: sum(R.get(s, {}).values()) for s in ('train', 'espeak')}
    n_chars = len(v.in_tokens) - 4 - len(v.langs)
    used = set(meta['tokens_used']) if isinstance(meta['tokens_used'], list) else set()
    out_phones = [t for t in v.out_tokens[7:] if t in meta['tokens']]
    L += ['## Summary', '',
          f'- **{len(v.langs)} languages**, local inventory of {meta["n_tokens"]} tokens '
          f'(gold fingerprint `{meta["gold_fingerprint"]}`), {len(used & set(out_phones))} of them used.',
          f'- **Training:** {tot["train"]:,} dictionary words ({totr["train"]:,} rows, one per pronunciation '
          f'variant) and {tot["espeak"]:,} eSpeak NG words ({totr["espeak"]:,} rows), '
          f'eSpeak NG {esp_meta.get("espeak_version")} at commit `{esp_meta.get("espeak_commit", "")[:7]}`.',
          f'- **Evaluation:** valid {tot["valid"]:,}, dev {tot["dev"]:,}, test {tot["test"]:,} words. '
          'A word is right if it matches any of its variants.',
          f'- **Vocabulary** (`vocab.json`, hash `{v.d["hash"]}`): input {v.n_in} ids ({n_chars} characters, '
          f'{len(v.langs)} language tags, 2 source tags, `<pad>` `<unk>`); output {v.n_out} ids.',
          f'- **Files:** `tmp/preprocessed/{lg}/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, '
          '`chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.', '']

    L += ['## Languages', '',
          '`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source '
          'tag the language uses at inference; `CharsiuG2P` is the baseline\'s test word accuracy on tokens, and on '
          'tokens + stress + length.', '',
          '| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % '
          '| infer | CharsiuG2P test % |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for l in v.langs:
        tags = meta['langs'][l]
        if tags:
            origin = ', '.join(f'{t} ({short_origin(lic[t]["source"])})' for t in tags if t in lic)
            license_ = '; '.join(sorted({lic[t]['license'] for t in tags if t in lic}))
        else:
            origin = 'none'
            license_ = lic.get(f'espeak_gen:{l}', {}).get('license', '')
        if not tags and f'espeak_gen:{l}' in lic:
            origin = 'none (eSpeak NG lexicon only)'
        es = f' [{100 * esp_share[l]:.1f}]' if esp_share[l] else ''
        b = base.get(l)
        L.append(f'| {l} | {origin} | {license_} | {fmt(w("train", l))} | {fmt(w("espeak", l))} | '
                 f'{fmt(w("valid", l))} | {fmt(w("dev", l))} | {fmt(w("test", l))} | '
                 f'{100 * share[l]:.1f}{es} | {v.infer_source[l]} | '
                 f'{f"{b[0]} / {b[1]}" if b else "–"} |')
    L.append('')
    L.append(f'eSpeak NG rows carry license `{lic.get("espeak_gen:" + next(iter(esp_meta["langs"])), {}).get("license", "")}`'
             ' unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).')
    L.append('')

    esp_langs = [l for l in v.langs if l in esp_meta['langs']]
    if esp_langs:
        L += ['## eSpeak NG data', '',
              'Generated by `training/preprocessing/espeak_generate.py`; only words not in the language\'s dictionary '
              '(any split) are kept. Word sources: Leipzig Corpora Collection packages (`leipzip_links.txt`, '
              'frequency at least 3), `sources/wordlist/`, eSpeak NG\'s own lexicon.', '',
              '| lang | voice | eSpeak test agreement % | words in | from Leipzig | kept (not in dictionary) |',
              '|---|---|---:|---:|---:|---:|']
        for l in esp_langs:
            m = esp_meta['langs'][l]
            agr = m.get('agreement_test')
            src = m.get('words_by_source', {})
            L.append(f'| {l} | {m.get("voice")} | {agr if agr is not None else "–"} | {m.get("rows", 0):,} | '
                     f'{src.get("leipzig", 0):,} | {fmt(w("espeak", l))} |')
        L.append('')

    rep = open(os.path.join(pre, 'report.md'), encoding='utf-8').read()
    m = re.search(r'^\| lang \| tags \| variants in.*?(?=\n\n)', rep, re.S | re.M)
    L += ['## Preprocessing losses', '',
          'From `report.md`. `dropped` = variants with a phoneme that has no token in this group\'s list; '
          '`leak` = dev/test words removed from train.', '']
    if m:
        L += [m.group(0), '']

    L += ['## Model input and output', '',
          '- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by '
          '`text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.',
          f'- Characters seen fewer than {v.d["min_char_count"]} times in train + eSpeak words are `<unk>`: '
          f'`{v.d["dropped_chars"]}`',
          '- **Output:** `<bos>`, local tokens with `ˈ ˌ` before and `ː ˑ` (and tones) after the token they mark, '
          '`<eos>`. Lossless: every row decodes back to its TSV columns (checked by `training.data.dataset`).',
          '- **Source tag:** a plain input token naming where a training row\'s labels come from. Nothing calls '
          'eSpeak NG at inference.', '']

    L += ['## Sampling (`TrainBatches` defaults)', '',
          '- A base language (es, es-419 and es-MX are one) gets weight n^0.3; eSpeak NG rows count half in n.',
          '- No base language gets more than twice the even share; the excess goes to the others.',
          '- eSpeak NG rows are at most half of a language\'s draws (all of them for a language with no dictionary).',
          '- Rows of each (language, source) are drawn without repeats until all are seen; token-budget batches '
          f'(16,384 ids); rows over 64 input or 96 output ids are left out ({tb.too_long}).', '']

    if NOTES.get(lg):
        L += ['## Notes', ''] + [f'- {n}' for n in NOTES[lg]] + ['']

    L += ['## Rebuild', '', '```sh',
          'bash scripts/build_espeak.sh                                   # pinned eSpeak NG',
          'python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt',
          'python training/preprocessing/espeak_generate.py',
          f'python training/preprocessing/prepare_dicts.py --lang-group {lg}',
          f'python -m training.data.vocab --lang-group {lg}',
          f'python -m training.data.dataset --lang-group {lg}             # encode, cache, check',
          f'python training/eval/baseline_charsiu.py --lang-group {lg} --splits valid test',
          f'python -m training.data.describe --lang-group {lg}',
          '```', '']
    return '\n'.join(L)


def write_index():
    groups = json.load(open(os.path.join(REPO, 'zerzabar', 'mappings', 'lang_group_inventories.json'),
                            encoding='utf-8'))
    names = sorted(set(groups['lang_to_lang_group'].values()))
    L = ['# Training data per language group', '',
         'One page per group, written by `python -m training.data.describe --lang-group <group>`.', '',
         '| group | state |', '|---|---|']
    for g in names:
        doc = os.path.join(DOCS, f'{g}.md')
        if os.path.exists(doc):
            L.append(f'| [{g}]({g}.md) | prepared |')
        else:
            L.append(f'| {g} | not prepared yet |')
    with open(os.path.join(DOCS, 'README.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', nargs='+', required=True)
    a = ap.parse_args()
    os.makedirs(DOCS, exist_ok=True)
    for g in a.lang_group:
        path = os.path.join(DOCS, f'{g}.md')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(describe(g))
        print('wrote', path)
    write_index()


if __name__ == '__main__':
    main()
