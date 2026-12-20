"""Runtime word rules, tried after the pins and the lexicon and before the network.

    acronym     an ALL-CAPS word is read letter by letter (English): NHS, ETF,
                plural MPs, possessive UK's. Tried before the lexicon. Short ones
                (2-3 letters) are spelled even when the lowercase word is in the
                lexicon (US, IT, UN), except common words (THE, AND, WHO: see
                COMMON_SHORT); longer ones only when the lexicon lacks them and
                they have no vowel letter (LGBTQ), otherwise they are read as a
                word (NASA from the lexicon, MAGA from the network). A pin
                overrides all of this.
    possessive  word's / words' (English): the word's own reading, plus
                ɪz after s z ʃ ʒ t͡ʃ d͡ʒ, s after p t k f θ, z otherwise.
    compound    a hyphenated word (any language): each part read on its own
                (pins, lexicon, rules, network) and joined: two-year, semi-final.
                Only when at least one part is known without the network; else
                the network reads the whole word (cavalli-sforza).
    context     a one-letter Slavic preposition takes the voicing of the next word
                (к дому ɡ, в школу f). Applied last, to a whole list of words
                (`clitic`, called by G2P.phonemize_words).

`plan_word` turns one word into pieces: fixed output ids, or a string that still
needs the network; group_model.py runs the network once for all of them.
"""
import re

# English letter names (US), IPA in the English dictionary's own notation (CMUdict
# style: tʃ dʒ as two tokens, dark ɫ, ə for ʌ), so spelled words use the same tokens
# as dictionary words. Converted through the same label pipeline as the pins.
LETTER_NAMES = {
    'en': {
        'a': 'ˈeɪ', 'b': 'ˈbi', 'c': 'ˈsi', 'd': 'ˈdi', 'e': 'ˈi', 'f': 'ˈɛf', 'g': 'ˈdʒi',
        'h': 'ˈeɪtʃ', 'i': 'ˈaɪ', 'j': 'ˈdʒeɪ', 'k': 'ˈkeɪ', 'l': 'ˈɛɫ', 'm': 'ˈɛm', 'n': 'ˈɛn',
        'o': 'ˈoʊ', 'p': 'ˈpi', 'q': 'ˈkju', 'r': 'ˈɑɹ', 's': 'ˈɛs', 't': 'ˈti', 'u': 'ˈju',
        'v': 'ˈvi', 'w': 'ˈdəbəɫju', 'x': 'ˈɛks', 'y': 'ˈwaɪ', 'z': 'ˈzi',
    },
}
SPELL_ALWAYS_MAX = 3            # ALL-CAPS words this short are spelled before the lexicon...
# ...unless they are one of these common words (headlines and shouting in capitals).
COMMON_SHORT = {
    'en': set('''a i am an and any are as at be but by can did do for get go got had has he
        her him his how if in is it its let may me my new no nor not now of off oh ok on one
        or our out own put say see she so the to too two up was way we who why yes yet you'''.split()),
}
VOWEL_LETTERS = set('AEIOUY')
POSSESSIVE_LANGS = {'en'}
SIBILANTS = {'s', 'z', 'ʃ', 'ʒ', 't͡ʃ', 'd͡ʒ'}
VOICELESS = {'p', 't', 'k', 'f', 'θ'}

# One-letter prepositions said as part of the next word: letter -> (voiceless, voiced).
# Before a voiced obstruent the second, before a voiceless one the first, and before a
# vowel or sonorant (v counts as one: к вам k) the reading of the word on its own.
_K, _S, _V = ('k', 'ɡ'), ('s', 'z'), ('f', 'v')
_SERBIAN = {'k': _K, 's': _S, 'к': _K, 'с': _S}
_CZECH = {'k': _K, 's': _S, 'v': _V, 'z': _S}
CLITICS = {
    'ru': {'к': _K, 'с': _S, 'в': _V},
    'uk': {'з': _S},
    'be': {'з': _S, 'к': _K},
    'bg': {'к': _K, 'с': _S, 'в': _V},
    'mk': {'к': _K, 'с': _S, 'в': _V},
    'sr': _SERBIAN, 'hbs': _SERBIAN, 'hbs-Cyrl': _SERBIAN, 'bs': _SERBIAN,
    'pl': {'w': _V, 'z': _S},
    'cs': _CZECH, 'sk': _CZECH,
}
VOICED_OBSTRUENTS = set('b d ɖ ɟ ɡ ɣ ɦ z ʐ ʒ ʑ d͡z d͡ʐ d͡ʒ d͡ʑ'.split())
VOICELESS_OBSTRUENTS = set('p t ʈ c k f s ʂ ʃ ɕ x χ t͡s t͡ʂ t͡ʃ t͡ɕ'.split())
_SECONDARY = re.compile('[ʲʰˠ\u032a]')          # palatalized, aspirated, velarized, dental


def clitic(lang, word, phonemes, next_phonemes):
    """The phoneme of a one-letter preposition before the next word, or None to leave it."""
    pair = CLITICS.get(lang, {}).get(word.lower())
    if not pair or len(phonemes) != 1 or phonemes[0] not in pair or not next_phonemes:
        return None
    first = _SECONDARY.sub('', next_phonemes[0])
    new = pair[1] if first in VOICED_OBSTRUENTS else pair[0] if first in VOICELESS_OBSTRUENTS else phonemes[0]
    return new if new != phonemes[0] else None


# German words read by their capital letter: lang -> word -> the reading (from 0) of the capitalized noun
CAPITALIZED = {'de': {'weg': 1}}                # Weg veːk "way", weg vɛk "away"


def capitalized(lang, word, variants):
    """The reading of `word` by its first letter, from the lexicon's `variants`."""
    n = CAPITALIZED.get(lang, {}).get(word.lower(), 0) if word[:1].isupper() else 0
    return variants[n] if n < len(variants) else variants[0]


ACRONYM = re.compile(r"^([A-Z]{2,})(s|'s)?$")


class WordRules:
    def __init__(self, vocab, encode_ipa):
        """encode_ipa(lang, ipa) -> output ids (Pins.encode)."""
        self.vocab = vocab
        self.encode_ipa = encode_ipa
        self._letters = {}
        self._ids = {}

    def letters(self, lang):
        if lang not in self._letters:
            names = LETTER_NAMES.get(lang)
            self._letters[lang] = ({c: self.encode_ipa(lang, ipa) for c, ipa in names.items()}
                                   if names else None)
        return self._letters[lang]

    def ids(self, lang, ipa):
        k = (lang, ipa)
        if k not in self._ids:
            self._ids[k] = self.encode_ipa(lang, ipa)
        return self._ids[k]

    def acronym(self, word, lang, in_lexicon):
        """ALL-CAPS word -> output ids spelled letter by letter, or None. Called
        before the lexicon: in_lexicon(word) says whether the lexicon (or a pin)
        has the lowercase word."""
        word = word.replace('’', "'")
        m = ACRONYM.match(word)
        letters = self.letters(lang)
        if not m or not letters:
            return None
        caps, suffix = m.group(1), m.group(2)
        if len(caps) <= SPELL_ALWAYS_MAX:
            if caps.lower() in COMMON_SHORT.get(lang, ()):
                return None
        elif in_lexicon(caps) or VOWEL_LETTERS & set(caps):
            return None
        out = []
        for c in caps.lower():
            out += letters[c]
        if suffix:                       # plural or 's: s / z / ɪz after the last letter name
            out += self.possessive_suffix(lang, out)
        return out

    def possessive(self, word, lang):
        """word's / words' -> (base word, needs_suffix) or None. Tried only after
        the lexicon (which has many possessives itself)."""
        if lang not in POSSESSIVE_LANGS:
            return None
        w = word.replace('’', "'")
        if len(w) > 3 and w.lower().endswith("'s"):
            return word[:-2], True
        if len(w) > 2 and w.endswith("'") and w[-2] in 'sS':
            return word[:-1], False
        return None

    def possessive_suffix(self, lang, base_ids):
        ph = self.vocab.decode_target(base_ids)[0]
        last = ph[-1] if ph else ''
        if last in SIBILANTS:
            return self.ids(lang, 'ɪz')
        if last in VOICELESS:
            return self.ids(lang, 's')
        return self.ids(lang, 'z')

    @staticmethod
    def compound(word):
        """Hyphenated word -> its parts (2+ non-empty), or None."""
        if '-' not in word:
            return None
        parts = [p for p in word.split('-') if p]
        return parts if len(parts) > 1 else None
