"""sources/own_readings.tsv: hand-written readings that replace the dictionary's.

prepare_dicts.py and prepare_fallback.py apply them to the training data (`apply`), and
training/lexicon.py to the lexicon of every model file (`load`), also for words it
otherwise leaves out (eSpeak NG's own lists, Pashto): these readings are ours.
"""
import os

from zerzabar.text_normalization import normalize_word

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(REPO, 'sources', 'own_readings.tsv')


def load(path=PATH):
    """-> {lang: {normalized word: [ipa, ...]}}"""
    out = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            lang, word, ipa = line.rstrip('\n').split('\t')
            out.setdefault(lang, {}).setdefault(normalize_word(word, lang), []).append(ipa)
    return out


def apply(splits, lang, label, add_to='train'):
    """Replace the readings in {split: {lang: {word: [label, ...]}}}, in place, in whichever
    split has the word; a word no split has goes to `add_to`. label(word, ipa) -> (label, reason).
    -> number of words."""
    words = load().get(lang, {})
    for w, ipas in words.items():
        labs = []
        for ipa in ipas:
            lab, why = label(w, ipa)
            if lab is None:
                raise SystemExit(f'{PATH}: {lang} {w} {ipa}: {why}')
            labs.append(lab)
        has = [s for s in splits if w in splits[s].get(lang, {})]
        for s in has or [add_to]:
            splits[s].setdefault(lang, {})[w] = [tuple(list(x) for x in lab) for lab in labs]
    return len(words)
