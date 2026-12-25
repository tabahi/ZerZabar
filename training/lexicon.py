"""Build a group's lexicon from its dictionary splits and attach it to a model file.

    python -m training.lexicon tmp/checkpoints/abjad/v001_abjad_f.pt            # in place
    python -m training.lexicon MODEL.pt --out MODEL_lex.pt --splits train valid dev test

Reads tmp/preprocessed/<lang_group>/<split>/<lang>.tsv (prepare_dicts.py), never the
espeak split nor a language whose labels all come from eSpeak NG (infer_source
'espeak', e.g. ps). Some dictionaries are themselves eSpeak NG output (ur, sd, ug:
DICT_LICENSES.tsv source 'eSpeak NG output'); their words that are in eSpeak NG's own
dictsource/<lang>_list are left out too, since those rows reproduce that GPL-3.0-or-later
lexicon (as ps's do). So are the train words listed in no_ship.tsv (extra sources with
ship=False in prepare_dicts.EXTRA_SOURCES: KaamelDict, GPL). Training still uses them. The readings
of sources/own_readings.tsv replace all of these. Russian words with ё are added in their usual
spelling with е too (spell_yo_as_ye), and the systematic faults of the German dictionary are repaired
(preprocessing/german.py). Variants keep their file
order (the dictionary's first reading first). train.py calls attach() at export.

The fallback model's lexicon has only the languages no group model reads (meta.json
new_langs): the others are looked up in their own group's model.
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from training.preprocessing import german, label_rules, own_readings     # noqa: E402
from zerzabar.group_model import FORMATS, GroupModel         # noqa: E402
from zerzabar.lang_codes import UND                  # noqa: E402
from zerzabar.lexicon import LEX_FORMAT, pack       # noqa: E402
from zerzabar.pins import Pins                      # noqa: E402
from zerzabar.vocab import Vocab                    # noqa: E402

PRE = os.path.join(REPO, 'tmp', 'preprocessed')
DICT_SPLITS = ('train', 'valid', 'dev', 'test')
ESPEAK_SRC = os.path.join(REPO, 'tmp', 'espeak-ng', 'src', 'dictsource')
LICENSES = os.path.join(REPO, 'sources', 'DICT_LICENSES.tsv')
YO_LANGS = {'ru'}                   # text in these leaves out the dots of ё (spell_yo_as_ye)


def espeak_dict_langs():
    """BCP 47 codes whose dictionary is eSpeak NG output (DICT_LICENSES.tsv source)."""
    from zerzabar.lang_codes import tag_to_bcp47
    out = set()
    with open(LICENSES, encoding='utf-8') as f:
        next(f)
        for line in f:
            tag, source = line.split('\t')[:2]
            if source.startswith('eSpeak NG output') and ':' not in tag:
                try:
                    out.add(tag_to_bcp47(tag))
                except Exception:
                    pass
    return out


def espeak_list_words(lang):
    """Normalized words of eSpeak NG's dictsource/<lang>_list (GPL-3.0-or-later)."""
    from zerzabar import text_normalization as TN
    from training.preprocessing.espeak_generate import LANGS
    name = LANGS.get(lang, {}).get('voice', lang).split('-')[0]    # arg -> an
    path = os.path.join(ESPEAK_SRC, f'{name}_list')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path}: needed to keep eSpeak NG lexicon entries out of the {lang} table '
                                '(scripts/build_espeak.sh)')
    words = set()
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.split('//')[0].strip()
            if line and line[0] not in '$(':
                words.add(TN.normalize_word(line.split()[0], lang))
    return words


def spell_yo_as_ye(entries):
    """Russian is mostly printed with е for ё, the dictionary spells ё: add идет, with the reading of идёт, in place.
    A spelling the dictionary has (все, звезды) keeps its own reading. -> number of words added."""
    new = {}
    for w in sorted(entries):
        ye = w.replace('ё', 'е')
        if ye not in entries:
            new.setdefault(ye, []).extend(v for v in entries[w] if v not in new.get(ye, []))
    entries.update(new)
    return len(new)


def repair_german(entries, vocab, encode):
    """preprocessing.german.repair on every reading, in place. -> number of words changed."""
    n = 0
    for w, vs in entries.items():
        new = []
        for v in vs:
            ipa = vocab.to_ipa(v)
            fixed = german.repair(w, ipa)
            ids = v if fixed == ipa else encode('de', fixed)
            if ids not in new:
                new.append(ids)
        if new != vs:
            entries[w] = new
            n += 1
    return n


def build(vocab, splits=DICT_SPLITS, pre_dir=None):
    """-> lexicon dict for a model file ('format', 'meta', 'langs': {lang: packed})."""
    pre_dir = pre_dir or os.path.join(PRE, vocab.lang_group)
    per_lang, counts, skipped = {}, {}, {}
    langs_in = set(vocab.langs)
    if UND in langs_in:
        with open(os.path.join(pre_dir, 'meta.json'), encoding='utf-8') as f:
            langs_in = set(json.load(f)['new_langs'])
    from_espeak = espeak_dict_langs()
    gpl = {}                                   # lang -> words of eSpeak NG's own <lang>_list
    no_ship = {}                               # lang -> train words of extra sources with ship=False
    ns_path = os.path.join(pre_dir, 'no_ship.tsv')
    if os.path.exists(ns_path):
        with open(ns_path, encoding='utf-8') as f:
            next(f)
            for line in f:
                lang, w, _ = line.rstrip('\n').split('\t')
                no_ship.setdefault(lang, set()).add(w)
    for split in splits:
        if split == 'espeak':
            raise ValueError('the espeak split is not shipped as a lexicon')
        d = os.path.join(pre_dir, split)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            lang = fn[:-4]
            if not fn.endswith('.tsv') or lang not in langs_in:
                continue
            if vocab.infer_source.get(lang) == 'espeak':      # ps: every split is eSpeak NG (GPL) labels
                continue
            if lang in from_espeak and lang not in gpl:
                gpl[lang] = espeak_list_words(lang)
            e = per_lang.setdefault(lang, {})
            with open(os.path.join(d, fn), encoding='utf-8') as f:
                next(f)
                for line in f:
                    w, ph, st, ln, tn = line.rstrip('\n').split('\t')
                    if w in gpl.get(lang, ()) or w in no_ship.get(lang, ()):
                        skipped[lang] = skipped.get(lang, 0) + 1
                        continue
                    ids = vocab.encode_target(ph.split(), [int(x) for x in st.split()],
                                              [int(x) for x in ln.split()], [int(x) for x in tn.split()])
                    vs = e.setdefault(w, [])
                    if ids not in vs:
                        vs.append(ids)
    encode = Pins(vocab).encode
    if 'de' in per_lang:
        repair_german(per_lang['de'], vocab, encode)
    # Our own readings (sources/own_readings.tsv) replace the dictionary's.
    for lang, words in own_readings.load().items():
        if lang in langs_in:
            e = per_lang.setdefault(lang, {})
            for w, ipas in words.items():
                e[w] = [encode(lang, label_rules.fix_ipa(w, ipa, lang)) for ipa in ipas]
    for lang in YO_LANGS & set(per_lang):
        spell_yo_as_ye(per_lang[lang])
    langs = {}
    for lang, e in sorted(per_lang.items()):
        langs[lang] = pack(e)
        counts[lang] = len(e)
    return {'format': LEX_FORMAT, 'langs': langs,
            'meta': {'splits': list(splits), 'vocab_hash': vocab.d['hash'], 'words': counts,
                     'espeak_dict_langs': sorted(from_espeak & set(per_lang)),
                     'skipped_espeak_list_rows': skipped,
                     'built': time.strftime('%Y-%m-%d')}}


def attach(model_file, out=None, splits=DICT_SPLITS):
    b = torch.load(model_file, map_location='cpu', weights_only=False)
    if b.get('format') not in FORMATS:
        raise ValueError(f'{model_file}: not a model file ({b.get("format")})')
    vocab = Vocab(b['vocab'])
    b['lexicon'] = build(vocab, splits)
    out = out or model_file
    torch.save(b, out)
    n = sum(b['lexicon']['meta']['words'].values())
    sk = b['lexicon']['meta']['skipped_espeak_list_rows']
    if sk:
        print('left out (eSpeak NG <lang>_list words, no_ship.tsv words):', ', '.join(f'{l} {c:,} rows' for l, c in sk.items()))
    print(f'lexicon: {n:,} words ({", ".join(f"{l} {c:,}" for l, c in b["lexicon"]["meta"]["words"].items())}) '
          f'-> {out} ({os.path.getsize(out) / 2**20:.1f} MB)')
    return out


def check(model_file, n=2000):
    """Every looked-up word comes back as its first variant; unknown words use the network."""
    g = GroupModel.load(model_file)
    lex = g.lexicon
    bad = 0
    for lang in lex.langs:
        t = lex._table(lang)
        words = [w for w in t if w != '\0arrays'][:n]
        for r in g.phonemize(words, lang):
            if r['source'] != 'lexicon' or r['ids'] != lex.get(r['word'], lang)[0]:
                bad += 1
    r = g.phonemize(['zzqxj'], lex.langs[0])[0]
    print(f'check: {bad} mismatches; unknown word source = {r["source"]}')
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('model')
    ap.add_argument('--out')
    ap.add_argument('--splits', nargs='+', default=list(DICT_SPLITS))
    a = ap.parse_args()
    out = attach(a.model, a.out, a.splits)
    sys.exit(0 if check(out) else 1)


if __name__ == '__main__':
    main()
