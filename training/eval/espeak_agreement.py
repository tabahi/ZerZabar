"""How closely eSpeak NG matches our dictionaries, per language.

    python training/eval/espeak_agreement.py --lang-group latin --split test [--untie-vowels no]

Uses the eSpeak NG of scripts/build_espeak.sh (tmp/espeak-ng/install) unless
PHONEMIZER_ESPEAK_LIBRARY / ESPEAK_DATA_PATH are set.

Runs eSpeak NG (through phonemizer) on the words of
tmp/preprocessed/<lang_group>/<split>/, labels its IPA with the same path as
the training data, and scores it like baseline_charsiu.py. High agreement means
eSpeak NG writes the dictionary's conventions and its output over new word
lists could be added as training data; low agreement means it would teach the
model a second style. Writes tmp/espeak/<lang_group>/{<split>/<lang>.tsv,report.md}.

Stress: eSpeak NG marks stress in every language, also where the dictionary
does not, so wa_ph (tokens only) is the number to read.
"""
import argparse
import json
import os
import sys

_ESPEAK = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       'tmp', 'espeak-ng', 'install')
# The pinned build of scripts/build_espeak.sh, unless the caller chose one.
os.environ.setdefault('PHONEMIZER_ESPEAK_LIBRARY', os.path.join(_ESPEAK, 'lib', 'libespeak-ng.so'))
os.environ.setdefault('ESPEAK_DATA_PATH', os.path.join(_ESPEAK, 'share', 'espeak-ng-data'))
import time
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'training', 'preprocessing'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from label_rules import fix_ipa                                   # noqa: E402
from prepare_dicts import label                                   # noqa: E402
from baseline_charsiu import read_split, score, write_report      # noqa: E402
from zerzabar.ipa import IPA_VOWELS                     # noqa: E402
import re                                                         # noqa: E402

# tie=True ties affricates (t͡ʃ, which the dictionaries write tied) and also
# diphthongs (a͡ɪ, which they write as two vowels): untie vowel + vowel.
_VOWEL_TIE = re.compile('([' + ''.join(sorted(IPA_VOWELS)) + r'][\u0300-\u036f\u02d0\u02d1]*)\u0361(?=[' + ''.join(sorted(IPA_VOWELS)) + '])')


def untie_vowels(ipa):
    return _VOWEL_TIE.sub(r'\1', ipa)

# BCP 47 -> eSpeak NG voice. Languages without a voice are left out.
VOICES = {
    'af': 'af', 'arg': 'an', 'az': 'az', 'bs': 'bs', 'ca': 'ca', 'cs': 'cs',
    'cy': 'cy', 'cy-sw': 'cy', 'da': 'da', 'de': 'de', 'en': 'en-us',
    'eo': 'eo', 'es': 'es', 'es-419': 'es-419', 'es-MX': 'es-419', 'et': 'et',
    'eu': 'eu', 'fi': 'fi', 'fr': 'fr-fr', 'fr-CA': 'fr-fr', 'ga': 'ga',
    'hu': 'hu', 'ia': 'ia', 'id': 'id', 'io': 'io', 'is': 'is', 'it': 'it',
    'la': 'la', 'la-eccl': 'la', 'lb': 'lb', 'lt': 'lt', 'mi': 'mi', 'ms': 'ms',
    'mt': 'mt', 'nb': 'nb', 'nl': 'nl', 'pap': 'pap', 'pl': 'pl', 'pt': 'pt',
    'pt-BR': 'pt-br', 'sk': 'sk', 'sl': 'sl', 'sq': 'sq', 'sv': 'sv',
    'sw': 'sw', 'tk': 'tk', 'tr': 'tr', 'uz': 'uz',
    'fa': 'fa', 'sd': 'sd', 'ug': 'ug', 'ur': 'ur',
    'ru': 'ru', 'uk': 'uk', 'be': 'be', 'bg': 'bg', 'mk': 'mk', 'sr': 'sr',
    'hbs': 'hr', 'hbs-Cyrl': 'sr', 'kk': 'kk', 'ba': 'ba', 'tt': 'tt',
    'el': 'el', 'grc': 'grc', 'hy': 'hy', 'hy-west': 'hyw', 'ka': 'ka',
    'ko': 'ko', 'am': 'am', 'hi': 'hi', 'or': 'or', 'ta': 'ta',
    'vi': 'vi', 'vi-c': 'vi-vn-x-central', 'vi-s': 'vi-vn-x-south',
    'zh': 'cmn', 'yue': 'yue', 'ja': 'ja', 'th': 'th', 'my': 'my',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lang-group', default='latin')
    ap.add_argument('--split', default='test')
    ap.add_argument('--data', default=os.path.join(REPO, 'tmp', 'preprocessed'))
    ap.add_argument('--out', default=os.path.join(REPO, 'tmp', 'espeak'))
    ap.add_argument('--njobs', type=int, default=16)
    ap.add_argument('--untie-vowels', choices=['yes', 'no'], default='yes',
                    help='write diphthongs as two vowels (a͡ɪ -> aɪ); affricates stay tied')
    args = ap.parse_args()

    from phonemizer.backend import EspeakBackend
    version = '.'.join(map(str, EspeakBackend.version()))
    lg, split = args.lang_group, args.split
    meta = json.load(open(os.path.join(args.data, lg, 'meta.json'), encoding='utf-8'))
    out_dir = os.path.join(args.out, lg + ('' if args.untie_vowels == 'yes' else '_tied'))
    os.makedirs(os.path.join(out_dir, split), exist_ok=True)
    results = {}
    for bcp in sorted(meta['langs']):
        voice = VOICES.get(bcp)
        path = os.path.join(args.data, lg, split, bcp + '.tsv')
        if not voice or not os.path.exists(path):
            print(f'{bcp}: no eSpeak NG voice, skipped')
            continue
        tag = meta['langs'][bcp][0]
        words = read_split(path)
        wl = list(words)
        t0 = time.time()
        backend = EspeakBackend(voice, with_stress=True, tie=True,
                                language_switch='remove-flags')
        ipas = [s.strip() for s in backend.phonemize(wl, njobs=args.njobs)]
        if args.untie_vowels == 'yes':
            ipas = [untie_vowels(s) for s in ipas]
        tot = defaultdict(int)
        with open(os.path.join(out_dir, split, bcp + '.tsv'), 'w', encoding='utf-8') as f:
            f.write('word\tipa\tph\tok_ph\tedits\tref\n')
            for w, ipa in zip(wl, ipas):
                lab, _ = label(fix_ipa(w, ipa, tag), tag, lg, keep_unk=True)
                pred = None if lab is None else lab[:3]
                r = score(pred, words[w])
                for k, v in r.items():
                    tot[k] += v
                tot['n'] += 1
                f.write('%s\t%s\t%s\t%d\t%d\t%s\n' % (
                    w, ipa, ' '.join(pred[0]) if pred else '', r['ph'], r['edits'],
                    ' | '.join(' '.join(v[0]) for v in words[w])))
        results[(split, bcp)] = tot
        print(f'{bcp:8} {voice:16} n={tot["n"]:5} wa_ph={100 * tot["ph"] / tot["n"]:5.1f} '
              f'per={100 * tot["edits"] / max(tot["ref_len"], 1):5.2f} ({time.time() - t0:.0f}s)',
              flush=True)
    write_report(os.path.join(out_dir, 'report.md'), lg, [split], meta, results,
                 title=f'eSpeak NG {version} against the dictionaries')
    with open(os.path.join(out_dir, 'report.md'), 'a', encoding='utf-8') as f:
        f.write(f'\neSpeak NG {version}. Voices: '
                + ', '.join(f'{b} `{VOICES[b]}`' for b in sorted(meta['langs']) if b in VOICES)
                + '\n')


if __name__ == '__main__':
    main()
