"""Per-language clean-up of dictionary labels, applied after prepare_dicts.label.

A rule maps (word, label) -> label, where a label is (ph, stress, length, tone),
lists of local tokens and their layers. Used by prepare_dicts for every split, so
train, valid and test follow one convention. Pins (model/pins.py) are not changed:
a pin is the user's own choice.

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
