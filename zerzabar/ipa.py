"""
IPA utilities: split an IPA string into phonemes and their layers.

An IPA string is not a list of phonemes: a single phoneme can span several
codepoints, so turning a string into countable units needs a segmenter:

    t͡ʃ   -> tie bar joins two base letters into one affricate
    pʰ    -> modifier letter (Lm) rides on the preceding base
    aː    -> length mark (Lm) rides on the preceding base
    ẽ     -> combining diacritic (Mn) rides on the preceding base
    ˈkæt  -> stress mark is suprasegmental, not a phoneme
    saː˩˩˦ -> tone letters (Sk) form a contour, not a phoneme

`segment_ipa` handles all of these. `decompose_ipa` splits the segments into
index-aligned phoneme / tone / stress / length layers. TONE_VOCAB, N_STRESS and
N_LENGTHS give the size of each layer's index space.

The `lang` argument of these functions is a dictionary tag (lang_codes: 'yue',
'zho-s', 'por-bz'), which picks the few language-specific readings (Chinese
unaspirated onsets).
"""

import unicodedata


# ---------------------------------------------------------------------------
# IPA character classes
# ---------------------------------------------------------------------------

TIE_BARS = {'͡', '͜'}                                  # ͡ (above), ͜ (below)
LENGTH_MARKS = {'ː', 'ˑ'}                              # ː ˑ
STRESS_MARKS = {'ˈ', 'ˌ', "'", '’', 'ˉ'}     # ˈ ˌ ' ’
TONE_LETTERS = {chr(c) for c in range(0x02e5, 0x02ea)}           # ˥ ˦ ˧ ˨ ˩
TONE_MISC = {'ꜛ', 'ꜜ', '↑', '↓', '↗',   # ꜛ ꜜ ↑ ↓ ↗ ↘
             '↘', '̋', '́', '̄', '̀',
             '̏', '̌', '̂'}
# Boundary / junk symbols that never carry phonetic content on their own.
BOUNDARIES = set('.|‖-‿#/[]()~ \t\n​‌‍')

# Tone diacritics double as vowel-quality marks in some languages, so they are
# only treated as tone when `tone_diacritics=True` is passed explicitly.
TONE_DIACRITICS = {'̋', '́', '̄', '̀', '̏',
                   '̌', '̂'}


def _is_modifier(ch):
    """Modifier letters (ʰ ʲ ʷ ˠ ˤ ⁿ ˡ ʼ) and combining marks ride on a base."""
    cat = unicodedata.category(ch)
    return cat in ('Mn', 'Me', 'Lm', 'Sk')


# ---------------------------------------------------------------------------
# Normalisation
#
# The CharsiuG2P training data is scraped from Wiktionary and is NOT uniformly
# IPA. Roughly 5% of all training tokens are transcription artifacts, and the
# model reproduces them at inference. Without this pass you end up allocating
# phoneme classes to what are really encoding accidents.
# ---------------------------------------------------------------------------

# Chao tone numerals (nan, and some zho varieties) — tone, not phonemes.
SUPERSCRIPT_TONE = set('⁰¹²³⁴⁵⁶⁷⁸⁹⁻')

# Same sound, different codepoint. Unify or you double-count.
CHAR_FIXES = {
    ':': 'ː',        # ASCII colon used as length (swe, yue)
    'g': 'ɡ',        # LATIN SMALL G -> SCRIPT G (the IPA one)
    'ʦ': 't͡s',       # deprecated ligatures (ltz, spa-latin, ger)
    'ʧ': 't͡ʃ',
    'ʣ': 'd͡z',
    'ʤ': 'd͡ʒ',
    'ʥ': 'd͡ʑ',
    'ʨ': 't͡ɕ',
    'ǝ': 'ə',        # TURNED E -> SCHWA (khm)
    'ł': 'ɫ',        # (kur)
    'X': 'x',        # (ltz)
    'ƹ': 'ʕ',        # (kur)
    # Greek look-alikes typed for IPA letters. NOTE beta, theta and chi are
    # genuine IPA symbols and must NOT be listed here.
    'ε': 'ɛ',        # GREEK SMALL EPSILON (fra-qu, grc)
    'α': 'ɑ', 'ο': 'o', 'ι': 'i', 'ν': 'v', 'ρ': 'r',
    # IPA writes the voiceless ring and the syllabic stroke ABOVE the letter
    # when it has a descender (ŋ̊, ŋ̍) and BELOW otherwise (n̥, n̩). They are the
    # same diacritic, so the corpus ends up with both spellings of one phoneme.
    '̊': '̥',   # ring above    -> ring below   (voiceless)
    '̍': '̩',   # line above    -> line below   (syllabic)
}

# Swedish (`swe`) is transcribed in SAMPA throughout rather than IPA
# ('PLANAVÄGEN -> plA:na%vE:gen'), and uzb/ger/swa/isl leak SAMPA capitals too
# ('Birinchi -> byɾˈynt͡Sy', where S is ʃ).
#
# IPA has no uppercase letters at all, so mapping capitals through SAMPA is
# unambiguous and safe to apply to every language.
SAMPA_UPPER = {
    'A': 'ɑ', 'E': 'ɛ', 'I': 'ɪ', 'O': 'ɔ', 'U': 'ʊ', 'Y': 'ʏ',
    'N': 'ŋ', 'S': 'ʃ', 'Z': 'ʒ', 'C': 'ɕ', 'T': 'θ', 'D': 'ð',
    'Q': 'ɒ', 'V': 'ʌ', 'J': 'ɲ', 'B': 'β', 'G': 'ɣ', 'H': 'ɥ',
    'L': 'ʎ', 'M': 'ɱ', 'R': 'ʀ', 'W': 'ʍ', 'X': 'x', 'K': 'ɬ',
    'F': 'ɸ', 'P': 'ʋ',
}
# Digits/brackets are SAMPA vowels, but only where the language uses SAMPA --
# elsewhere digits are tone. Applied for `swe` only.
SAMPA_SWE_EXTRA = {'}': 'ʉ', '2': 'ø', '9': 'œ', '0': 'ɵ', '@': 'ə', '{': 'æ'}
# In SAMPA a trailing backtick marks retroflexion: n` -> ɳ
SAMPA_RETROFLEX = {'n': 'ɳ', 't': 'ʈ', 'd': 'ɖ', 's': 'ʂ', 'l': 'ɭ', 'r': 'ɽ'}


def normalize_ipa(ipa, lang=None):
    """Repair the known encoding artifacts in CharsiuG2P output.

    Pass the language tag so language-specific schemes (Swedish SAMPA) are
    handled. Returns a plain IPA string, still unsegmented.
    """
    if not ipa:
        return ipa

    # Russian marks optional palatalisation as ⁽ʲ⁾; keep the ʲ, drop the parens.
    ipa = ipa.replace('⁽', '').replace('⁾', '')

    # SAMPA retroflex is written base + backtick: n` -> ɳ
    if '`' in ipa:
        out = []
        i = 0
        while i < len(ipa):
            ch, nxt = ipa[i], (ipa[i + 1] if i + 1 < len(ipa) else '')
            if nxt == '`' and ch.lower() in SAMPA_RETROFLEX:
                out.append(SAMPA_RETROFLEX[ch.lower()])
                i += 2
            else:
                out.append(ch)
                i += 1
        ipa = ''.join(out)

    if lang == 'swe':
        ipa = ''.join(SAMPA_SWE_EXTRA.get(ch, ch) for ch in ipa)

    ipa = ipa.replace('%', 'ˌ').replace('*', '').replace('"', 'ˈ')

    # Decompose first, so a precomposed letter (å = a + ring above) exposes its
    # combining mark to the diacritic fixes below.
    ipa = unicodedata.normalize('NFD', ipa)

    # Uppercase first (SAMPA), then the codepoint unifications.
    ipa = ''.join(SAMPA_UPPER.get(ch, ch) for ch in ipa)
    ipa = ''.join(CHAR_FIXES.get(ch, ch) for ch in ipa)

    # Wiktionary typos: a modifier typed twice ('qatˤˤala' in ara, 't͡͡s').
    # Collapsing them keeps tˤˤ as tˤ rather than losing the pharyngealisation
    # when the backoff later peels an unknown segment down to bare t.
    # Tone letters are Sk and so look like modifiers, but a repeated tone letter
    # is a real contour (Thai ˩˩˦ is low-low-rising) and must survive.
    out = []
    for ch in ipa:
        if (out and ch == out[-1] and (ch in TIE_BARS or _is_modifier(ch))
                and ch not in TONE_LETTERS and ch not in SUPERSCRIPT_TONE
                and ch not in TONE_MISC):
            continue
        out.append(ch)
    ipa = ''.join(out)

    # ʼ marks ejectives on consonants, but fra/fra-qu also use it on vowels as
    # an h-aspiré/liaison marker ('du haut de' -> dyʼodə), which is not a phone.
    out = []
    for ch in ipa:
        if ch == 'ʼ':
            # look back past any diacritics to find the base it rides on
            prev = next((c for c in reversed(out) if not _is_modifier(c)), '')
            if prev in IPA_VOWELS:
                continue
        out.append(ch)
    return ''.join(out)


def segment_ipa(ipa, keep_stress=False, keep_tone=False, keep_length=True,
                keep_diacritics=True, tone_diacritics=False, split_ties=False,
                normalize=True, lang=None):
    """Split an IPA string into a list of phoneme tokens.

    keep_stress      emit ˈ / ˌ as their own tokens instead of dropping them
    keep_tone        emit tone-letter contours (˧˩˦) as their own tokens
    keep_length      keep the ː / ˑ length mark attached to its vowel
    keep_diacritics  keep combining marks and modifier letters on the base
    tone_diacritics  also treat ́  ̀  ̄  ̌  ̂ as tone rather than vowel quality
    split_ties       break t͡ʃ into t + ʃ instead of keeping one affricate token
    normalize        repair encoding artifacts first (see `normalize_ipa`)
    lang             language tag, needed for Swedish SAMPA
    """
    if not ipa:
        return []

    if normalize:
        ipa = normalize_ipa(ipa, lang=lang)

    # NFD so precomposed forms (ẽ) and decomposed forms (e + U+0303) segment
    # identically. Tie bars and modifier letters are unaffected by NFD.
    ipa = unicodedata.normalize('NFD', ipa)

    tone_set = TONE_LETTERS | TONE_MISC | SUPERSCRIPT_TONE
    if not tone_diacritics:
        tone_set -= TONE_DIACRITICS

    tokens = []
    cur = ''
    pending_tie = False

    def flush():
        nonlocal cur, pending_tie
        if cur:
            tokens.append(unicodedata.normalize('NFC', cur))
        cur = ''
        pending_tie = False

    for ch in ipa:
        if ch in TIE_BARS:
            # A tie bar with nothing before it is stray; ignore it.
            if cur and not split_ties:
                cur += ch
                pending_tie = True
            elif cur and split_ties:
                pending_tie = True   # consume the next base as a separate token
            continue

        if ch in STRESS_MARKS:
            flush()
            if keep_stress:
                tokens.append('ˈ' if ch in ('ˈ',) else 'ˌ')
            continue

        if ch in tone_set:
            flush()
            if keep_tone:
                # Contours are runs of tone letters: ˧ + ˩ + ˦ -> one token.
                if tokens and tokens[-1] and tokens[-1][-1] in tone_set:
                    tokens[-1] += ch
                else:
                    tokens.append(ch)
            continue

        if ch in BOUNDARIES:
            flush()
            continue

        if ch in LENGTH_MARKS:
            if keep_length and cur:
                cur += ch
            continue

        if _is_modifier(ch):
            if keep_diacritics and cur:
                cur += ch
            continue

        # A base letter.
        if pending_tie:
            if split_ties:
                flush()
                cur = ch
            else:
                cur += ch
                pending_tie = False
        else:
            flush()
            cur = ch

    flush()
    return tokens


def strip_to_base(token):
    """Reduce a phoneme token to its bare base letter(s): pʰ -> p, aː -> a."""
    out = ''.join(ch for ch in unicodedata.normalize('NFD', token)
                  if not _is_modifier(ch) and ch not in TIE_BARS)
    return unicodedata.normalize('NFC', out)


# ---------------------------------------------------------------------------
# Layered decomposition
#
# Tone, stress and length are suprasegmental: they belong to a syllable, not to
# a segment. Folding them into the phoneme label multiplies the inventory
# (aː, á, âː, ... are all separate labels) for no acoustic gain. Modelling them
# as parallel output layers keeps the segment inventory small and lets each
# layer have its own head.
# ---------------------------------------------------------------------------

IPA_VOWELS = set('iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ')
SYLLABIC = '̩'   # combining vertical line below


def is_vowel(token):
    """True for vowels and for syllabic consonants (n̩, l̩) - i.e. anything that
    can be a syllable nucleus and therefore carry tone/stress."""
    nfd = unicodedata.normalize('NFD', token)
    if SYLLABIC in nfd:
        return True
    base = strip_to_base(token)
    return bool(base) and base[0] in IPA_VOWELS


def strip_length(token):
    """Remove length marks, returning (segment_without_length, length_level)."""
    nfd = unicodedata.normalize('NFD', token)
    n_long = nfd.count('ː')
    half = 'ˑ' in nfd
    seg = ''.join(ch for ch in nfd if ch not in LENGTH_MARKS)
    level = 2 if n_long else (1 if half else 0)
    return unicodedata.normalize('NFC', seg), level


# Mandarin and Cantonese write their unaspirated onsets (pinyin and Jyutping
# b, d, g, z, j, zh) as p, t, k, t s, t ɕ, ʈ ʂ, which puts the stops in one class
# with Cantonese's unreleased coda stops and splits each affricate in two. They
# are b, d, ɡ, d͡z, d͡ʑ, d͡ʐ here. A coda is followed by its syllable's tone
# letter, so "directly before a vowel or glide" finds the onsets, and a coda t
# followed by an onset s never reads as an affricate. Aspirated onsets (t sʰ,
# t ɕʰ, ʈ ʂʰ) are unchanged. A word with no tone letter is a foreign word and
# keeps its spelling. Min Nan is left out: it has a real voiced series.
VOICED_ONSET_TAGS = frozenset({'zho-s', 'zho-t', 'yue'})
VOICED_ONSET = {'p': 'b', 't': 'd', 'k': 'ɡ'}
VOICED_AFFRICATE = {('t', 's'): 'd͡z', ('t', 'ɕ'): 'd͡ʑ', ('ʈ', 'ʂ'): 'd͡ʐ'}
ONSET_FOLLOWERS = frozenset('wjɥɚ')  # glides, and the ɚ of zhi, which is_vowel excludes


def _voice_unaspirated_onsets(toks):
    """`segment_ipa` tokens with each unaspirated syllable onset written voiced.

    An affricate's two tokens become one, so the result can be shorter.
    """
    if not any(t and t[0] in TONE_LETTERS for t in toks):
        return toks

    def opens_syllable(i):
        return i < len(toks) and (is_vowel(toks[i])
                                  or strip_to_base(toks[i]) in ONSET_FOLLOWERS)

    out, i = [], 0
    while i < len(toks):
        affricate = VOICED_AFFRICATE.get(tuple(toks[i:i + 2]))
        if affricate and opens_syllable(i + 2):
            out.append(affricate)
            i += 2
            continue
        t = toks[i]
        out.append(VOICED_ONSET[t] if t in VOICED_ONSET and opens_syllable(i + 1) else t)
        i += 1
    return out


def decompose_ipa(ipa, lang=None, tone_diacritics=False):
    """Split an IPA string into parallel, index-aligned layers.

    Returns a dict of equal-length lists, one entry per segment:
        segments  phoneme without length mark   ['pʰ', 'a', 's', 'a']
        length    0 short / 1 half / 2 long     [0, 2, 0, 2]
        tone      contour on that syllable      ['', '˧', '', '˩˩˦']
        stress    0 none / 1 primary / 2 sec.   [0, 0, 0, 0]

    Tone attaches to the most recent nucleus; stress to the next one.
    """
    toks = segment_ipa(ipa, lang=lang, keep_stress=True, keep_tone=True,
                       keep_length=True, keep_diacritics=True,
                       tone_diacritics=tone_diacritics)
    if lang in VOICED_ONSET_TAGS:
        toks = _voice_unaspirated_onsets(toks)

    segments, length, tone, stress = [], [], [], []
    pending_stress = 0
    last_nucleus = -1

    for t in toks:
        if t in ('ˈ', 'ˌ'):
            pending_stress = 1 if t == 'ˈ' else 2
            continue
        if t and (t[0] in TONE_LETTERS or t[0] in SUPERSCRIPT_TONE
                  or t[0] in TONE_MISC):
            # Tone belongs to the syllable just closed. If that nucleus already
            # carries a tone we are in a new syllable whose nucleus is a
            # syllabic consonant written without the ̩ diacritic (bare m/n/ŋ,
            # common in yue/nan/zho) -- attach to the last segment instead, or
            # the contours of adjacent syllables silently concatenate.
            idx = last_nucleus
            if idx < 0 or tone[idx]:
                idx = len(segments) - 1
            if idx >= 0:
                tone[idx] = (tone[idx] + t) if tone[idx] else t
                last_nucleus = idx
            continue

        seg, lvl = strip_length(t)
        segments.append(seg)
        length.append(lvl)
        tone.append('')
        if is_vowel(seg):
            last_nucleus = len(segments) - 1
            stress.append(pending_stress)
            pending_stress = 0
        else:
            stress.append(0)

    # A stress mark sits before the onset, so push it onto the nucleus it opens.
    out = {'segments': segments, 'length': length, 'tone': tone, 'stress': stress}
    return out


_CHAO = {'˥': '5', '˦': '4', '˧': '3', '˨': '2', '˩': '1'}
_SUPER = {'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
          '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁻': '-'}


def normalize_tone(tone, keep_sandhi=False):
    """Put both tone encodings into one numeric Chao form.

    The data uses tone letters (˧˥, in tha/vie/yue/zho) and superscript Chao
    digits (²¹⁻⁵³, in nan) for the same thing. Left as-is you get two disjoint
    tone vocabularies. Returns e.g. '35', '214', '44-22'.

    keep_sandhi  keep Min Nan's underlying-to-surface notation ('44-22');
                 otherwise only the underlying tone is kept ('44').
    """
    if not tone:
        return ''
    out = ''.join(_CHAO.get(c, _SUPER.get(c, c)) for c in tone)
    if not keep_sandhi:
        out = out.split('-')[0]
    return out


# Tone contours found across the corpus, in unified numeric form (see
# `normalize_tone`). Index 0 is "no tone", so an atonal language is all zeros
# and the tone head simply never fires.
TONE_VOCAB = ['', '35', '21', '33', '45', '51', '32', '214', '55', '24', '3',
              '312', '5', '13', '2', '212', '42', '44', '53', '22', '4', '114']
TONE_INDEX = {t: i for i, t in enumerate(TONE_VOCAB)}
N_TONES = len(TONE_VOCAB)

# Stress and length are small ordinal scales, not flags. Length in particular is
# TERNARY: the half-long mark ˑ is rare (well under 0.1% of segments) but real,
# so a binary head would quietly mislabel it. Collapse HALF into LONG yourself
# if you want two classes -- do not assume two.
STRESS_NONE, STRESS_PRIMARY, STRESS_SECONDARY = 0, 1, 2
N_STRESS = 3

LENGTH_SHORT, LENGTH_HALF, LENGTH_LONG = 0, 1, 2
N_LENGTHS = 3
