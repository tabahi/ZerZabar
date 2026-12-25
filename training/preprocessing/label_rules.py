"""Per-language clean-up of dictionary labels, applied after prepare_dicts.label.

A rule maps (word, label) -> label, where a label is (ph, stress, length, tone),
lists of local tokens and their layers. Used by prepare_dicts for every split, so
train, valid and test follow one convention. Pins (model/pins.py) are not changed:
a pin is the user's own choice.

`fix_ipa` runs before the label is made, on the IPA string, where that string still says
something the label no longer does (the dot of eSpeak NG's r.). Every reader of Urdu and
Sindhi IPA calls it: the dictionaries, the eSpeak NG rows, sources/own_readings.tsv, the
lexicon of a model file.

Urdu and Sindhi (eSpeak NG output):

    r. in a word spelled with ڑ (ur) or ڙ (sd)   -> ɽ   eSpeak's name for the sound; "." is a syllable
                                                        break elsewhere (ipa.BOUNDARIES), which left r.
                                                        ڑھ is ɽ h, two tokens

Urdu only:

    final ں, read as i u e o a + n               -> ĩ ũ ẽ õ ã, no n; length and stress stay. Other vowels
                                                        (ə, ʌ) and consonants before the n: left as they are
    a stop + h, spelled with ھ (پھر phˈɪr)       -> pʰ bʰ tʰ ... one token, as in most words; with ہ or ح
                                                        (بدحال) it is two sounds and stays
    ʂ (ص)  ʐ ð (ظ ذ)                             -> s  z   one sound each in Urdu

pt-BR (Wiktionary por-bz) lists several regional readings per word, while test
words usually keep one of them at random: acabar a k a b a ʁ / ɹ / ɻ / χ,
abacate ...t e / t i / t͡ʃ i. The rule writes every word in one reference accent
(the Rio / São Paulo standard, the most common form in the data), so the
variants collapse:

    strong and syllable-final r   ʁ h χ x ɦ ɹ ɻ r, ɾ before a consonant or at the
                                  end -> ʁ  (the tap ɾ between vowels stays)
    t ʃ, d ʒ written untied       -> t͡ʃ, d͡ʒ
    t, d before i ĩ ɪ j           -> t͡ʃ, d͡ʒ
    unstressed final a e o ɪ ʊ    -> ɐ i u i u  (also before a final s/z); the
                                  data has no stress marks, so a word spelled
                                  with a final á à â é ê ó ô keeps its vowel
    s, z before a consonant / end ʃ ʒ -> s z
    l, ɫ before a consonant / end -> w
"""

import re

RETROFLEX_R = {'urd': 'ڑ', 'ur': 'ڑ', 'snd': 'ڙ', 'sd': 'ڙ'}      # dictionary tag or BCP 47 code -> letter
URDU = frozenset({'urd', 'ur'})
NASAL = {'i': 'ĩ', 'u': 'ũ', 'e': 'ẽ', 'o': 'õ', 'a': 'ã'}
_FINAL_N = re.compile('(?<![\u0361\u035c])([iueoa])([ːˑ]?)n$')     # not the second half of a diphthong
_TRAILING = re.compile(r'[\W_]+$')                                 # a quote or an invisible joiner after the word
_ASPIRATES = [(letter + 'ھ', stop, re.compile(f'{stop}(?:ʰ|hh?)'))
              for letter, stop in zip('پبتٹچجدڈکگ', 'pbtʈcɟdɖkɡ')]
_URDU_MERGE = str.maketrans({'ʂ': 's', 'ʐ': 'z', 'ð': 'z'})


def fix_ipa(word, ipa, tag):
    """The IPA of `word` after the rules above (the same string for any other language)."""
    letter = RETROFLEX_R.get(tag)
    if letter and letter in word:
        ipa = ipa.replace('r.', 'ɽ')
    if tag in URDU:
        ipa = ipa.strip().translate(_URDU_MERGE)
        for spelled, stop, sound in _ASPIRATES:
            n = word.count(spelled)
            if n and len(sound.findall(ipa)) == n:               # else a stop + ہ is in the word too: unclear which
                ipa = sound.sub(stop + 'ʰ', ipa)
        if _TRAILING.sub('', word).endswith('ں'):
            ipa = _FINAL_N.sub(lambda m: NASAL[m.group(1)] + m.group(2), ipa)
    return ipa


PT_BR_VOWELS = frozenset('a e i o u ɐ ɛ ɔ ɪ ʊ ã ẽ ĩ õ ũ ɐ̃'.split())
PT_BR_RHOTICS = frozenset('ʁ h χ x ɦ ɹ ɻ r'.split())
PT_BR_GLIDES = frozenset('j w j̃ w̃'.split())
PT_BR_FINAL = {'a': 'ɐ', 'e': 'i', 'o': 'u', 'ɪ': 'i', 'ʊ': 'u'}
PT_BR_STRESSED_END = frozenset('áàâéêóô')
PT_BR_PALATAL = {'t': 't͡ʃ', 'd': 'd͡ʒ'}
PT_BR_PALATAL_NEXT = frozenset('i ĩ ɪ j'.split())
PT_BR_TIE = {('t', 'ʃ'): 't͡ʃ', ('d', 'ʒ'): 'd͡ʒ'}


def _pt_br(word, lab):
    ph, st, ln, tn = (list(x) for x in lab)

    # Tie t ʃ and d ʒ: the merged token keeps the first token's layers.
    i = 0
    while i + 1 < len(ph):
        tied = PT_BR_TIE.get((ph[i], ph[i + 1]))
        if tied:
            ph[i] = tied
            for x in (ph, st, ln, tn):
                del x[i + 1]
        i += 1

    def coda(i):
        """Nothing or a consonant follows (not a vowel or glide)."""
        return i + 1 >= len(ph) or (ph[i + 1] not in PT_BR_VOWELS and ph[i + 1] not in PT_BR_GLIDES)

    for i, p in enumerate(ph):
        if p in PT_BR_RHOTICS or (p == 'ɾ' and coda(i)):
            ph[i] = 'ʁ'
        elif p in ('l', 'ɫ') and coda(i):
            ph[i] = 'w'
        elif p == 'ʃ' and coda(i):
            ph[i] = 's'
        elif p == 'ʒ' and coda(i):
            ph[i] = 'z'

    # The final vowel, before an optional final s/z.
    end = len(ph) - 1
    if end > 0 and ph[end] in ('s', 'z'):
        end -= 1
    spelled = word.rstrip('s')
    if ph[end] in PT_BR_FINAL and not (spelled and spelled[-1] in PT_BR_STRESSED_END):
        ph[end] = PT_BR_FINAL[ph[end]]

    for i in range(len(ph) - 1):
        if ph[i] in PT_BR_PALATAL and ph[i + 1] in PT_BR_PALATAL_NEXT:
            ph[i] = PT_BR_PALATAL[ph[i]]

    return ph, st, ln, tn


RULES = {'por-bz': _pt_br}     # dictionary tag (data/<split>/<tag>.tsv) -> rule


def apply(word, lab, tag):
    """The label after the rule of dictionary `tag` (the same label when it has none)."""
    rule = RULES.get(tag)
    return rule(word, lab) if rule else lab
