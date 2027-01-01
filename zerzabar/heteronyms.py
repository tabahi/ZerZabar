"""Heteronyms: words spelled alike and read differently (record, live, object, read, lead).

The dictionary lists every reading of such a word, in no useful order. The table `mappings/heteronyms.tsv` (lang,
word, sense, ipa), built by scripts/build_heteronyms.py from eSpeak NG's English rules (GPL-3.0-or-later; see
NOTICE.md) and hand-written French, Urdu, Mandarin and Russian lists, says which words these are, and which reading is the usual one. That default is what a heteronym gets:
you pick another with word^2 in the text. English words that differ in a final s / z (use, house, close, excuse, abuse)
are read by the words next to them, always, without a model (voicing.py). So are the noun / verb pairs (record, subject,
estimate) when heteronyms_auto is off and those words settle it; else they get the default. A Mandarin character named by a
word that has it (银行的行) is read as in that word, always.

With heteronyms_auto=True small classifiers pick the reading from the whole sentence instead (readings.py), for the words
they were trained on, and for many Urdu words more whose readings were found in Hindi (`more`). They run only for a heteronym with words around it, never on a pinned word.

    python -m zerzabar.heteronyms MODEL.pt          # check the table against a model's lexicon
"""
import os
import re
import sys

from . import text_normalization as TN
from . import voicing

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mappings', 'heteronyms.tsv')
MORE_PATH = os.path.join(os.path.dirname(TABLE_PATH), 'readings_ur.tsv')
BROKEN_PATH = os.path.join(os.path.dirname(TABLE_PATH), 'broken_words.tsv')

TONES = re.compile('[˥˦˧˨˩]+')
GRAMMAR = set('都还還只为為得地应應')              # also words of grammar: 首都的都是 is "are all"
AFTER_NAME = set('字 不 不是 是 还是 還是 和 跟 与 與 吗 嗎 吧 呢 啊 对 對'.split())   # not 增长的长效机制


def resolve_device(device):
    """'auto' -> 'cuda', 'mps' or 'cpu', what torch finds first; any other device as given."""
    if str(device) != 'auto':
        return str(device)
    import torch
    mps = getattr(torch.backends, 'mps', None)
    return 'cuda' if torch.cuda.is_available() else 'mps' if mps and mps.is_available() else 'cpu'



def named(words, i, before, choices):
    """The reading of a Mandarin character that the word before it names (快乐的乐, 银行的行), or None. `before` is the ipa of
    that word, `choices` the readings of the character. Only at the end of the text or before a word of AFTER_NAME."""
    if words[i - 1] != '的' or len(words[i - 2]) < 2 or words[i - 2].count(words[i]) != 1:
        return None
    after = next((w for w in words[i + 1:] if w), None)
    if after and (words[i] in GRAMMAR or after not in AFTER_NAME):
        return None
    word, at = words[i - 2], words[i - 2].index(words[i])
    tones, sounds = TONES.findall(before), TONES.sub('', before)
    if len(tones) != len(word):
        return None
    fits = sounds.startswith if at == 0 else sounds.endswith if at == len(word) - 1 else sounds.__contains__
    found = [c for c in choices if TONES.findall(c) == [tones[at]] and fits(TONES.sub('', c))]
    return found[0] if len(found) == 1 else None


class BrokenWords:
    """Words that texts write in pieces, one of which would be taken for a heteronym: Urdu ملا قات for ملاقات. The table is
    mappings/broken_words.tsv (scripts/build_broken_words.py). Only pieces with nothing but spaces between them are joined."""

    def __init__(self, path=BROKEN_PATH):
        self._words, self._rx = {}, {}
        with open(path, encoding='utf-8') as f:
            for line in f:
                if not line.startswith('#') and line.strip():
                    lang, pieces, word = line.rstrip('\r\n').split('\t')
                    self._words.setdefault(lang, {})[pieces] = word
        for lang, words in self._words.items():
            runs = '|'.join(r'\s+'.join(map(re.escape, p.split())) for p in sorted(words, key=len, reverse=True))
            self._rx[lang] = re.compile(rf'(?<![\w\u064b-\u065f\u0670])(?:{runs})(?![\w\u064b-\u065f\u0670])')

    def join(self, text, lang):
        rx = self._rx.get(lang)
        return rx.sub(lambda m: self._words[lang][' '.join(m[0].split())], text) if rx else text


class Heteronyms:
    """The table of heteronyms: lang -> word -> {sense: ipa}. `more`: lang -> word -> [ipa, ...], the Urdu words whose readings
    were found in Hindi (mappings/readings_ur.tsv). Without heteronyms_auto these are read as if they were not listed, and
    without a warning: the list is long and its first reading is only what the dictionary or the network says."""

    def __init__(self, path=TABLE_PATH, more=MORE_PATH):
        self.table, self.more = {}, {}
        if os.path.exists(more):
            with open(more, encoding='utf-8') as f:
                for line in f:
                    if not line.startswith('#') and line.strip():
                        lang, word, *ipas = line.rstrip('\r\n').split('\t')
                        self.more.setdefault(lang, {})[word] = ipas
        self._ids = {}
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    lang, word, sense, ipa = line.rstrip('\r\n').split('\t')
                    self.table.setdefault(lang, {}).setdefault(word, {})[sense] = ipa

    def __len__(self):
        return sum(len(v) for t in self.table.values() for v in t.values())

    def langs(self):
        return sorted(self.table)

    def readings(self, lang, norm):
        """The readings of a known heteronym, the default first (word^1, word^2, ... number them), else []."""
        senses = self.table.get(lang, {}).get(norm)
        if not senses:
            return list(self.more.get(lang, {}).get(norm, ()))
        first = senses.get('default') or senses.get('noun')
        return list(dict.fromkeys(([first] if first else []) + list(senses.values())))

    def ids(self, model, lang, norm, ipa):
        """The model's output ids for `ipa`: the word's own lexicon variant, else encoded like a pin."""
        key = (id(model), lang, norm, ipa)
        if key not in self._ids:
            found = None
            for v in (model.lexicon.get(norm, lang) if model.lexicon else None) or ():
                if model.vocab.to_ipa(v) == ipa:
                    found = v
                    break
            if found is None:
                from .pins import PinError
                try:
                    found = model.pins.encode(lang, ipa)
                except PinError:
                    found = None
            self._ids[key] = found
        return self._ids[key]

    def apply(self, model, lang, words, readings, chooser=None):
        """Words and their readings (ipa, source, ph, stress, length, tone) -> (the readings, heteronyms chosen;
        the indices of the words that the sentence decided: the rules of voicing.py, or `chooser` (a
        readings.ReadingPicker)). Without either, or for a word on its own, a heteronym gets its default reading. A reading
        other than the dictionary's first has source 'context' when the sentence decided it."""
        out, asked = list(readings), set()
        table = self.table.get(lang)
        if not table:
            return out, asked
        more = self.more.get(lang, {}) if chooser and sum(map(bool, words)) > 1 else {}
        if chooser and hasattr(chooser, 'vectors'):
            at = [i for i, w in enumerate(words) if w and readings[i][1] in ('lexicon', 'model')
                  and chooser.knows(lang, TN.normalize_word(w, lang))]
            if len(at) > 1:
                chooser.vectors(lang, words, at)
        for i, w in enumerate(words):
            r = readings[i]
            if more and r[1] in ('lexicon', 'model') and TN.normalize_word(w, lang) in more:
                norm = TN.normalize_word(w, lang)
                ids = self.ids(model, lang, norm, chooser.pick(lang, words, i, norm)) if norm not in table else None
                if ids is not None:
                    ph, st, ln, tn = model.vocab.decode_target(ids)
                    out[i] = (model.vocab.to_ipa(ids), 'context', tuple(ph), tuple(st), tuple(ln), tuple(tn))
                    asked.add(i)
                    continue
            if r[1] != 'lexicon' or (len(w) > 1 and w.isupper()):
                continue
            norm = TN.normalize_word(w, lang)
            if norm not in table:
                continue
            ipa, source = self.readings(lang, norm)[0], 'lexicon'
            alone = not any(words[:i] + words[i + 1:])
            name = named(words, i, readings[i - 2][0], self.readings(lang, norm)) if i > 1 and lang in ('zh', 'zh-Hant') else None
            if name:
                ipa, source = name, 'context'
                asked.add(i)
            elif lang == 'en' and norm in voicing.WORDS and not alone:
                ipa, source = table[norm][voicing.sense(words, i)], 'context'
                asked.add(i)
            elif chooser and not alone and chooser.knows(lang, norm):
                ipa, source = chooser.pick(lang, words, i, norm), 'context'
                asked.add(i)
            elif lang == 'en' and {'noun', 'verb'} <= table[norm].keys() and 'past' not in table[norm] and norm not in voicing.BY_EAR:
                found = None if alone else voicing.noun_or_verb(words, i)
                if found:
                    ipa, source = table[norm][found], 'context'
                    asked.add(i)
            if ipa == r[0]:
                continue
            ids = self.ids(model, lang, norm, ipa)
            if ids is None:
                continue
            ph, st, ln, tn = model.vocab.decode_target(ids)
            out[i] = (model.vocab.to_ipa(ids), source, tuple(ph), tuple(st), tuple(ln), tuple(tn))
        return out, asked


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python -m zerzabar.heteronyms MODEL.pt')
    from .group_model import GroupModel
    m = GroupModel.load(sys.argv[1])
    h = Heteronyms()
    bad = n = 0
    for lang in h.langs():
        if lang not in m.vocab.langs:
            continue
        for word, senses in sorted(h.table[lang].items()):
            variants = [m.vocab.to_ipa(v) for v in (m.lexicon.get(word, lang) or [])] if m.lexicon else []
            for sense, ipa in senses.items():
                n += 1
                note = ''
                if ipa not in variants:
                    note = 'not a lexicon variant (encoded like a pin)'
                    if h.ids(m, lang, word, ipa) is None:
                        note = 'CANNOT BE ENCODED'
                        bad += 1
                    print(f'{lang}\t{word}\t{sense}\t{ipa}\t# {note}')
    print(f'{n} rows, {bad} bad', file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
