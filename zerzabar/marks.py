"""Marks in the text that set the stress, length and tone layers of one word.

    b!ook        ! before a letter: its sound carries the (primary) stress
    sea~         ~ after a letter: its sound is long
    ma=214       =N after a letter: the tone of its syllable; only in a language whose dictionary has that tone

! and ~ need to know which sound a letter stands for (align.py), so they work in the languages with an alignment
table. =N needs only the syllable: the k-th character of a Han word, else the word's only syllable; with a table,
the syllable of the letter in any word.
"""
import unicodedata

from .ipa import is_vowel as _is_ipa_vowel

STRESS, LENGTH, TONE = '!', '~', '='
_VOWEL_LETTERS = 'aeiouy'
# oʊ, aɪ: the mark sits on the first element. German writes the second as a full vowel (ae, ao, ɔø).
_DIPHTHONGS = {(a, b) for a in 'aeoɔ' for b in 'ɪʊ'}
_MORE_DIPHTHONGS = {'de': {('a', 'e'), ('a', 'o'), ('ɔ', 'ø')}}


def is_vowel(token):
    """ipa.is_vowel, and the r-coloured ɝ ɚ (bird, butter), which it leaves out."""
    return token[0] in 'ɝɚ' or _is_ipa_vowel(token)


def _letter(c):
    return unicodedata.category(c)[0] in 'LM'


def extract(text, tones=()):
    """Text -> (the text without its marks, [(kind, index into that text of the marked letter, tone value)]).
    `tones`: the tone values a mark may set; =N with any other N stays in the text."""
    out, marks, i, last = [], [], 0, ''            # last: the letter just before, marks aside
    while i < len(text):
        c = text[i]
        if c == STRESS and i + 1 < len(text) and _letter(text[i + 1]):
            marks.append((STRESS, len(out), None))
            i += 1
            continue
        if c == LENGTH and last:
            marks.append((LENGTH, len(out) - 1, None))
            i += 1
            continue
        if c == TONE and last:
            j = i + 1
            while j < len(text) and text[j] in '0123456789':
                j += 1
            if text[i + 1:j] in tones and (j == len(text) or not text[j].isdigit()):
                marks.append((TONE, len(out) - 1, text[i + 1:j]))
                i = j
                continue
        out.append(c)
        last = c if _letter(c) else ''
        i += 1
    return ''.join(out), marks


def tone_candidates(text):
    """The N of every letter=N in the text, whether or not the language has such a tone."""
    return extract(text, _Any())[1]


class _Any:
    def __contains__(self, value):
        return bool(value)


def _han(word):
    return bool(word) and all('\u3400' <= c <= '\u9fff' or c >= '\U00020000' for c in word)


def _syllables(ph, tone, n=None):
    """Each syllable as the indices of its vowels (else of its toned sound). With `n` expected syllables, the toned
    sounds are taken one per syllable if they number n, as adjacent vowels of two syllables look like one."""
    toned = [i for i, t in enumerate(tone) if t]
    if n and len(toned) == n:
        return [[i] for i in toned]
    out = []
    for i, p in enumerate(ph):
        if is_vowel(p) or tone[i]:
            if out and out[-1][-1] == i - 1:
                out[-1].append(i)
            else:
                out.append([i])
    return out


def _sounds(align, ph, letter):
    """The sounds a mark on this letter reaches: the letter's own, else (a silent letter) the nearest vowel's,
    looking left first."""
    if align[letter]:
        return align[letter]
    for d in range(1, len(align)):
        for k in (letter - d, letter + d):
            if 0 <= k < len(align):
                vowels = [i for i in align[k] if is_vowel(ph[i])]
                if vowels:
                    return vowels
    return []


def _target(align, word, ph, letter, diphthongs):
    """The one sound a ! or ~ on this letter sets, or None. A vowel letter that only shares a consonant (the e of
    "ne" = n) is silent: its mark goes to a vowel."""
    sounds = _sounds(align, ph, letter)
    vowels = [i for i in sounds if is_vowel(ph[i])]
    base = unicodedata.normalize('NFD', word[letter])[0]
    if not vowels and base in _VOWEL_LETTERS:
        silent = [[] if k == letter or not any(is_vowel(ph[i]) for i in a) else a for k, a in enumerate(align)]
        vowels = [i for i in _sounds(silent, ph, letter) if is_vowel(ph[i])]
    if not vowels:
        return sounds[0] if sounds else None
    i = vowels[0]
    return i - 1 if i and (ph[i - 1], ph[i]) in diphthongs else i


def apply(marks, word, ph, stress, length, tone, aligner=None, lang=''):
    """Set the layers of one word (lists, changed in place) as `marks` say. `word` is the word without them, as
    the dictionary spells it; mark positions index it. Tone values are indices into ipa.TONE_VOCAB.
    Returns the reasons of the marks that could not be applied."""
    align = aligner.align(word, ph) if aligner and ph else None
    stressed, failed = [], []
    diphthongs = _DIPHTHONGS | _MORE_DIPHTHONGS.get(lang.split('-')[0], set())
    for kind, letter, value in marks:
        if not ph or not 0 <= letter < len(word):
            failed.append('there is no sound to mark')
            continue
        target = _target(align, word, ph, letter, diphthongs) if align else None
        if kind == TONE:
            han = _han(word)
            syl = _syllables(ph, tone, len(word) if han else None)
            if han and len(syl) == len(word):
                run = syl[letter]
            elif len(syl) == 1:
                run = syl[0]
            elif target is not None and syl:
                run = min(syl, key=lambda s: (min(abs(i - target) for i in s), s[0] < target))
            else:
                failed.append('which syllable is meant is unknown')
                continue
            tone[next((i for i in run if tone[i]), run[-1])] = value
        elif target is None:
            failed.append(f'{kind} needs a letter-to-sound table, which this language or word does not have')
        elif kind == STRESS:
            stressed.append(target)
        else:
            length[target] = 2
    if stressed:                                  # the marked sounds take the primary stress from the others
        for i, s in enumerate(stress):
            if s == 1:
                stress[i] = 0
        for i in stressed:
            stress[i] = 1
    return failed
