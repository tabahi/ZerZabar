"""
Numbers in text -> the words that are spoken.

The G2P reads words, not digits: none of its training dictionaries spell
numbers, so a raw "9" comes out as noise. This module does two things:

1. `NUMBER_RE` finds number tokens in running text so that `split_words` keeps
   each one whole: "3,5", "1.000", "50%", "9th", "covid19", and the ordinal dot
   of "9. Mai". It does not need the language.
2. `verbalize(token, lang)` turns one such token into the words a speaker says,
   in that language: ('1984', 'en') -> ['nineteen', 'eighty', 'four'].

The aligner's word stays the token of the text ("1984"); the G2P
phonemizes the spoken words and joins their IPA under that one word. A token
without digits is returned unchanged.

Two engines:
- `num2words` (LGPL-2.1) for the languages in NUM2WORDS: cardinals, ordinals,
  and the year reading where it differs from the cardinal (YEAR_LANGS).
- DIGITS for the others: the number is read digit by digit with the
  language's digit names. This is a stopgap and is meant to be replaced by
  real tables, language by language, where it matters. A language in neither
  table (ancient languages with no digit convention: egy, syc) gets [], so the
  token is left out rather than read as noise.

What is read how:
    1984 (in YEAR_LANGS, 1100-1999)  year reading       nineteen eighty-four
    leading zero, or > 15 digits     digit by digit     007 -> zero zero seven
    3,5 / 3.5 (DECIMAL_POINT)        int, word, digits  drei komma fünf
    1.000 / 1,000 / 1 000            grouped integer    (group = 3 digits)
    9th, 1er, 2º, "9." + word        ordinal            (ORDINAL_SUFFIX, DOT_ORDINAL)
    50% / %50                        number + PERCENT   (prefix in some langs)
    covid19, 5km                     letters kept, digits as a cardinal
    anything else with digits        each digit run as a cardinal
Case and gender agreement is not modelled: forms are the dictionary form
(nominative, masculine).

Only the standard library is imported at module level; num2words is imported
the first time a number is verbalized.
"""
import re
import unicodedata

from . import lang_codes as _lc


# ---------------------------------------------------------------------------
# Finding numbers in text
# ---------------------------------------------------------------------------

# Between digit groups: . , ' and the no-break spaces. A plain space is not
# accepted: "5 100" is as often two numbers as one.
_GROUP_SEPS = ".,'   "
# letters* digits (sep digits)* letters* , with optional % on either side, and
# a trailing dot when a word follows (the ordinal dot; verbalize decides by
# language whether it is one). \d is every Unicode decimal digit.
# Hyphenated parts on either side stay in the word: 9th-graders, covid-19.
NUMBER_RE = re.compile(
    r"(?<!\w)%?(?:[^\W_]+-)*[^\W\d_]*\d+(?:[" + _GROUP_SEPS + r"]\d+)*[^\W\d_]*"
    r"(?:-[^\W_]+)*%?(?:\.(?=\s+\w))?")
# For unspaced scripts the letters around a number are other words (2024年).
NUMBER_RE_BARE = re.compile(
    r"%?\d+(?:[" + _GROUP_SEPS + r"]\d+)*%?")


def has_digit(text):
    return any(ch.isdecimal() for ch in text)


def ascii_digits(text):
    """Every Unicode decimal digit (۲, ２, ९) -> 0-9."""
    return ''.join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch
                   for ch in text)


# ---------------------------------------------------------------------------
# Language tables. Keys are BCP 47 codes; `_lookup` falls back from the full
# code to the bare language ('fr-CA' -> 'fr').
# ---------------------------------------------------------------------------

NUM2WORDS = {
    'am': 'am', 'az': 'az', 'be': 'be', 'ca': 'ca', 'cs': 'cs', 'cy': 'cy',
    'da': 'da', 'de': 'de', 'en': 'en', 'eo': 'eo', 'es': 'es', 'fa': 'fa',
    'fi': 'fi', 'fr': 'fr', 'hu': 'hu', 'id': 'id', 'is': 'is', 'it': 'it',
    'ja': 'ja', 'kk': 'kz', 'ko': 'ko', 'lt': 'lt', 'ms': 'id', 'nb': 'no',
    'nl': 'nl', 'pl': 'pl', 'pt': 'pt', 'pt-BR': 'pt_BR', 'ru': 'ru',
    'sk': 'sk', 'sl': 'sl', 'sr': 'sr', 'bs': 'sr', 'hbs': 'sr',
    'hbs-Cyrl': 'sr', 'sv': 'sv', 'th': 'th', 'tr': 'tr', 'uk': 'uk',
    'vi': 'vi', 'ar': 'ar', 'ro': 'ro', 'bn': 'bn', 'he': 'he', 'kn': 'kn',
    'lv': 'lv', 'te': 'te', 'tg': 'tg',
}
# Serbian in Cyrillic script: num2words writes Latin.
CYRILLIC_SERBIAN = {'sr', 'hbs-Cyrl'}

# Where the year reading differs from the cardinal (and num2words gets it right).
YEAR_LANGS = {'en', 'de', 'nl', 'da', 'nb'}

# Languages whose decimal separator is '.'; everywhere else it is ','.
DECIMAL_POINT = {'en', 'ja', 'ko', 'zh', 'zh-Hant', 'yue', 'nan', 'th', 'hi',
                 'ta', 'or', 'sa', 'ur', 'sd', 'ms', 'tl', 'sw', 'ga', 'mt',
                 'mi', 'cy', 'my', 'ug', 'fa', 'am', 'he',
                 'bn', 'kn', 'te'}

# Ordinal written as "9." (followed by a word).
DOT_ORDINAL = {'de', 'lb', 'da', 'nb', 'is', 'fi', 'et', 'cs', 'sk', 'sl',
               'pl', 'hu', 'tr', 'lt', 'sr', 'bs', 'hbs', 'hbs-Cyrl', 'se'}

# Ordinal written with a letter suffix: 9th, 1er, 2e, 3º.
ORDINAL_SUFFIX = {
    'en': {'st', 'nd', 'rd', 'th'},
    'fr': {'er', 're', 'ère', 'e', 'è', 'ème', 'eme', 'ème'},
    'es': {'º', 'ª', 'o', 'a', '°'},
    'pt': {'º', 'ª', 'o', 'a', '°'},
    'it': {'º', 'ª', 'o', 'a', '°'},
    'gl': {'º', 'ª', 'o', 'a'},
    'ca': {'r', 'n', 't', 'è', 'a', 'º', 'ª'},
    'nl': {'e', 'ste', 'de'},
    'eo': {'a'},
}

# (word, position): 'after' the number, or 'before' it (tr yüzde elli).
PERCENT = {
    'en': 'percent', 'de': 'prozent', 'lb': 'prozent', 'fr': 'pour cent',
    'es': 'por ciento', 'pt': 'por cento', 'it': 'per cento', 'ca': 'per cent',
    'gl': 'por cento', 'nl': 'procent', 'af': 'persent', 'sv': 'procent',
    'da': 'procent', 'nb': 'prosent', 'is': 'prósent', 'fi': 'prosenttia',
    'et': 'protsenti', 'pl': 'procent', 'cs': 'procent', 'sk': 'percent',
    'sl': 'odstotkov', 'hu': 'százalék', 'lt': 'procentų', 'eo': 'procentoj',
    'id': 'persen', 'ms': 'peratus', 'cy': 'y cant', 'sq': 'përqind',
    'az': 'faiz', 'uz': 'foiz', 'tk': 'göterim', 'tl': 'porsiyento',
    'mt': 'fil-mija', 'el': 'τοις εκατό', 'ru': 'процентов', 'uk': 'відсотків',
    'be': 'працэнтаў', 'bg': 'процента', 'mk': 'проценти', 'kk': 'пайыз',
    'tt': 'процент', 'ba': 'процент', 'sr': 'посто', 'hbs-Cyrl': 'посто',
    'bs': 'posto', 'hbs': 'posto', 'hy': 'տոկոս', 'ka': 'პროცენტი',
    'fa': 'درصد', 'ur': 'فیصد', 'hi': 'प्रतिशत', 'ta': 'சதவீதம்',
    'ja': 'パーセント', 'ko': '퍼센트', 'vi': 'phần trăm', 'th': 'เปอร์เซ็นต์',
}
PERCENT_BEFORE = {
    'tr': 'yüzde', 'eu': 'ehuneko', 'sw': 'asilimia', 'zh': '百分之',
    'zh-Hant': '百分之', 'yue': '百分之',
}

# The word read between the integer and the fraction digits.
DECIMAL_WORD = {
    'en': 'point', 'de': 'komma', 'lb': 'komma', 'nl': 'komma', 'af': 'komma',
    'sv': 'komma', 'da': 'komma', 'nb': 'komma', 'is': 'komma', 'fr': 'virgule',
    'es': 'coma', 'ca': 'coma', 'gl': 'coma', 'pt': 'vírgula', 'it': 'virgola',
    'fi': 'pilkku', 'et': 'koma', 'pl': 'przecinek', 'cs': 'čárka',
    'sk': 'čiarka', 'sl': 'vejica', 'hu': 'egész', 'tr': 'virgül',
    'az': 'vergül', 'lt': 'kablelis', 'eo': 'komo', 'id': 'koma', 'ms': 'perpuluhan',
    'cy': 'pwynt', 'eu': 'koma', 'sq': 'presje', 'mt': 'punt', 'tl': 'punto',
    'sw': 'nukta', 'ru': 'запятая', 'uk': 'кома', 'be': 'коска', 'bg': 'запетая',
    'mk': 'запирка', 'sr': 'запета', 'hbs-Cyrl': 'запета', 'bs': 'zarez',
    'hbs': 'zarez', 'kk': 'үтір', 'tt': 'өтер', 'ba': 'өтөр', 'el': 'κόμμα',
    'hy': 'ստորակետ', 'ka': 'მძიმე', 'fa': 'ممیز', 'ur': 'اعشاریہ',
    'hi': 'दशमलव', 'ta': 'புள்ளி', 'ja': 'テン', 'ko': '점', 'vi': 'phẩy',
    'th': 'จุด', 'zh': '点', 'zh-Hant': '點', 'yue': '點',
}

# Digit names 0-9 for the languages num2words does not cover (read digit by
# digit), spelled as the language's dictionary spells them (macrons in la, none
# in ang, reformed spelling for hy-west, which falls back to hy). Many
# dictionaries lack these common words; scripts/check_normalizer.py lists the
# names it could not find.
DIGITS = {
    'af': 'nul een twee drie vier vyf ses sewe agt nege',
    'ang': 'naht an twegen þreo feower fif siex seofon eahta nigon',
    'arg': 'zero un dos tres quatro cinco seis siet ueito nueu',
    'enm': 'nought oon two thre foure fyve sixe sevene eighte nyne',
    'et': 'null üks kaks kolm neli viis kuus seitse kaheksa üheksa',
    'eu': 'zero bat bi hiru lau bost sei zazpi zortzi bederatzi',
    'ga': 'náid aon dó trí ceathair cúig sé seacht ocht naoi',
    'gl': 'cero un dous tres catro cinco seis sete oito nove',
    'ia': 'zero un duo tres quatro cinque sex septe octo novem',
    'io': 'zero un du tri quar kin sis sep ok non',
    'la': 'nihil ūnus duo trēs quattuor quīnque sex septem octō novem',
    'la-eccl': 'nihil ūnus duo trēs quattuor quīnque sex septem octō novem',
    'lb': 'null eent zwee dräi véier fënnef sechs siwen aacht néng',
    'mi': 'kore tahi rua toru whā rima ono whitu waru iwa',
    'mt': 'żero wieħed tnejn tlieta erbgħa ħamsa sitta sebgħa tmienja disgħa',
    'pap': 'zero un dos tres kuater sinku seis shete ocho nuebe',
    'se': 'nolla okta guokte golbma njeallje vihtta guhtta čieža gávcci ovcci',
    'sq': 'zero një dy tre katër pesë gjashtë shtatë tetë nëntë',
    'sw': 'sifuri moja mbili tatu nne tano sita saba nane tisa',
    'tk': 'nol bir iki üç dört bäş alty ýedi sekiz dokuz',
    'tl': 'sero isa dalawa tatlo apat lima anim pito walo siyam',
    'uz': 'nol bir ikki uch toʻrt besh olti yetti sakkiz toʻqqiz',
    'ady': 'зыри зы тӏу щы плӏы тфы хы блы и бгъу',
    'ba': 'нуль бер ике өс дүрт биш алты ете һигеҙ туғыҙ',
    'bg': 'нула едно две три четири пет шест седем осем девет',
    'mk': 'нула еден два три четири пет шест седум осум девет',
    'tt': 'нуль бер ике өч дүрт биш алты җиде сигез тугыз',
    'el': 'μηδέν ένα δύο τρία τέσσερα πέντε έξι επτά οκτώ εννέα',
    'grc': 'οὐδέν εἷς δύο τρεῖς τέτταρες πέντε ἕξ ἑπτά ὀκτώ ἐννέα',
    'hy': 'զրո մեկ երկու երեք չորս հինգ վեց յոթ ութ ինը',
    'ka': 'ნული ერთი ორი სამი ოთხი ხუთი ექვსი შვიდი რვა ცხრა',
    'hi': 'शून्य एक दो तीन चार पाँच छह सात आठ नौ',
    'or': 'ଶୂନ ଏକ ଦୁଇ ତିନି ଚାରି ପାଞ୍ଚ ଛଅ ସାତ ଆଠ ନଅ',
    'sa': 'शून्यम् एकम् द्वे त्रीणि चत्वारि पञ्च षट् सप्त अष्ट नव',
    'ta': 'பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது',
    'sd': 'صفر هڪ ٻه ٽي چار پنج ڇهه ست اٺ نو',
    'ug': 'نۆل بىر ئىككى ئۈچ تۆت بەش ئالتە يەتتە سەككىز توققۇز',
    'ur': 'صفر ایک دو تین چار پانچ چھ سات آٹھ نو',
    'zh': '零 一 二 三 四 五 六 七 八 九',
    'zh-Hant': '零 一 二 三 四 五 六 七 八 九',
    'yue': '零 一 二 三 四 五 六 七 八 九',
    'my': 'သုည တစ် နှစ် သုံး လေး ငါး ခြောက် ခုနစ် ရှစ် ကိုး',
}
DIGITS = {k: unicodedata.normalize('NFC', v.lower()).split(' ') for k, v in DIGITS.items()}

_LATIN_TO_SERBIAN_CYRILLIC = [
    ('lj', 'љ'), ('nj', 'њ'), ('dž', 'џ'),
    *zip('abvgdđežzijklmnoprstćufhcčš', 'абвгдђежзијклмнопрстћуфхцчш'),
]


def _lookup(table, lang):
    if lang in table:
        return table[lang]
    base = lang.split('-')[0]
    return table.get(base)


def _member(names, lang):
    return lang in names or lang.split('-')[0] in names


def _canonical(lang):
    """Any spelling lang_codes accepts (BCP 47, a CharsiuG2P tag) -> BCP 47."""
    if lang in _lc.TAG_TO_ISO:
        return _lc.tag_to_bcp47(lang)
    try:
        return _lc.tag_to_bcp47(_lc.bcp47_to_tag(lang))
    except _lc.UnsupportedLanguageError:
        return lang          # a language CharsiuG2P never had (ps): keep the code


def _words(text):
    """num2words output -> plain lowercase words (no commas, no hyphens)."""
    text = text.lower().replace('-', ' ').replace(',', ' ')
    return [w for w in text.split() if w]


def _hira_to_kata(text):
    return ''.join(chr(ord(c) + 0x60) if 'ぁ' <= c <= 'ゖ' else c for c in text)


def _to_serbian_cyrillic(text):
    out, i = [], 0
    pairs = dict(_LATIN_TO_SERBIAN_CYRILLIC)
    while i < len(text):
        if text[i:i + 2] in pairs:
            out.append(pairs[text[i:i + 2]])
            i += 2
        else:
            out.append(pairs.get(text[i], text[i]))
            i += 1
    return ''.join(out)


class _Speller:
    """Number -> words for one language."""

    def __init__(self, lang):
        self.lang = lang
        self.n2w = _lookup(NUM2WORDS, lang)
        self.digits = _lookup(DIGITS, lang)
        self.ok = bool(self.n2w or self.digits)

    def _n2w(self, n, to='cardinal'):
        from num2words import num2words
        kw = {'reading': True} if self.n2w == 'ja' else {}
        text = num2words(n, lang=self.n2w, to=to, **kw)
        if self.n2w == 'ja':
            text = _hira_to_kata(text)
        if self.lang in CYRILLIC_SERBIAN:
            text = _to_serbian_cyrillic(text.lower())
        return _words(text)

    def digit_by_digit(self, s):
        out = []
        for d in s:
            if self.n2w:
                out += self._n2w(int(d))
            elif self.digits:
                out.append(self.digits[int(d)])
        return out

    def cardinal(self, s, year_ok=False):
        """`s` is a string of ASCII digits."""
        if (len(s) > 1 and s[0] == '0') or len(s) > 15 or not self.n2w:
            return self.digit_by_digit(s)
        n = int(s)
        try:
            if year_ok and self.lang in YEAR_LANGS and 1100 <= n <= 1999:
                return self._n2w(n, to='year')
            return self._n2w(n)
        except Exception:                       # num2words has gaps (am, ...)
            return self.digit_by_digit(s)

    def ordinal(self, s):
        if not self.n2w or len(s) > 15:
            return self.cardinal(s)
        try:
            return self._n2w(int(s), to='ordinal')
        except Exception:
            return self.cardinal(s)

    def decimal(self, int_part, frac):
        word = _lookup(DECIMAL_WORD, self.lang)
        return (self.cardinal(int_part) + ([word] if word else [])
                + self.digit_by_digit(frac))


def _parse(num, lang):
    """'1.234,5' -> ('1234', '5'); None if it is not one well-formed number."""
    dec = '.' if _member(DECIMAL_POINT, lang) else ','
    groups = [c for c in _GROUP_SEPS if c != dec]
    int_part, frac = num, ''
    if num.count(dec) == 1:                   # the language's decimal separator
        int_part, frac = num.split(dec)
    elif num.count(dec) > 1:
        return None
    parts = re.split('[' + re.escape(''.join(groups)) + ']', int_part)
    if len(parts) > 1 and not (1 <= len(parts[0]) <= 3
                               and all(len(p) == 3 for p in parts[1:])):
        return None
    return ''.join(parts), frac


_SPELLERS = {}


def _speller(lang):
    if lang not in _SPELLERS:
        _SPELLERS[lang] = _Speller(lang)
    return _SPELLERS[lang]


def verbalize(token, lang):
    """One token -> the list of words spoken for it, in `lang` (BCP 47 or tag).

    A token without digits comes back as [token]. A language with no number
    table gives [] for a token with digits.
    """
    if not has_digit(token):
        return [token]
    lang = _canonical(lang)
    sp = _speller(lang)
    if not sp.ok:
        return []
    if '-' in token.strip('-'):
        return [w for part in token.split('-') if part for w in verbalize(part, lang)]
    tok = ascii_digits(unicodedata.normalize('NFC', token)).lower()

    pct_before = tok.startswith('%')
    pct_after = tok.endswith('%')
    tok = tok.strip('%')
    dot = tok.endswith('.')
    tok = tok.rstrip('.')

    m = re.fullmatch(r'([^\W\d_]*)(\d+(?:[' + _GROUP_SEPS + r']\d+)*)([^\W\d_]*)', tok)
    if not m:
        # Not one number: read each run of digits, keep the letters.
        out = []
        for run in re.findall(r'\d+|[^\W\d_]+', tok):
            out += sp.cardinal(run) if run.isdigit() else [run]
        return out
    prefix, num, suffix = m.groups()
    parsed = _parse(num, lang)
    if parsed is None:
        words = [w for run in re.findall(r'\d+', num) for w in sp.cardinal(run)]
    else:
        int_part, frac = parsed
        ordinal_suffixes = _lookup(ORDINAL_SUFFIX, lang) or set()
        is_ordinal = not frac and not prefix and (
            (suffix and suffix in ordinal_suffixes)
            or (dot and not suffix and _member(DOT_ORDINAL, lang)))
        if is_ordinal:
            words = sp.ordinal(int_part)
            suffix = ''
        elif frac:
            words = sp.decimal(int_part, frac)
        else:
            plain = not prefix and not suffix and not (pct_before or pct_after) \
                and num.isdigit() and len(num) == 4
            words = sp.cardinal(int_part, year_ok=plain)

    out = ([prefix] if prefix else []) + words + ([suffix] if suffix else [])
    if pct_before or pct_after:
        before = _lookup(PERCENT_BEFORE, lang)
        after = _lookup(PERCENT, lang)
        if before:
            out = before.split(' ') + out
        elif after:
            out = out + after.split(' ')
    return out


# ---------------------------------------------------------------------------
# Script normalization of one word
#
# The same word reaches the G2P in several encodings: Arabic presentation forms
# (ﻣ for م), Arabic yeh and kaf in Persian text, tatweel, directional marks.
# `normalize_word` maps them onto the one spelling the language's dictionary
# uses. Training data (training/preprocessing) and the G2P's inference both go
# through it, so the model only ever sees that spelling.
# ---------------------------------------------------------------------------

_DROP = {'ـ', '‍', '‎', '‏', '؜', '‪', '‫',
         '‬', '‭', '‮', '⁦', '⁧', '⁨', '⁩',
         '﻿', '​'}       # tatweel, ZWJ, direction marks, BOM, ZWSP
# Per language, from counts in its dictionary (the minority spelling first).
_LETTER_MAP = {
    'fa': {'ي': 'ی', 'ى': 'ی', 'ك': 'ک'},
    'ur': {'ي': 'ی', 'ى': 'ی', 'ك': 'ک'},
    'sd': {'ی': 'ي', 'ى': 'ي'},     # Sindhi writes Arabic yeh; ڪ and ک are two letters
    # Pashto: eSpeak NG's ps_list (its only lexicon) folds ي into ی; ې ۍ ئ stay.
    'ps': {'ي': 'ی', 'ى': 'ی', 'ك': 'ک'},
    # Punjabi (Shahmukhi) and Saraiki are written with Urdu's letters; Saraiki's
    # implosives ٻ ڄ ݙ ڳ stay.
    'pnb': {'ي': 'ی', 'ى': 'ی', 'ك': 'ک'},
    'skr': {'ي': 'ی', 'ى': 'ی', 'ك': 'ک'},
}


def _presentation_form(ch):
    o = ord(ch)
    return 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF


def normalize_word(word, lang):
    """One word -> the spelling its language's dictionary uses (NFC, lowercase).

    `lang` is a BCP 47 code or a CharsiuG2P tag. Words with digits are not
    touched (see `verbalize`).
    """
    word = unicodedata.normalize('NFC', word.lower())
    if any(_presentation_form(ch) for ch in word):
        word = ''.join(unicodedata.normalize('NFKC', ch) if _presentation_form(ch) else ch
                       for ch in word)
    if any(ch in _DROP for ch in word):
        word = ''.join(ch for ch in word if ch not in _DROP)
    table = _lookup(_LETTER_MAP, _canonical(lang))
    if table:
        word = ''.join(table.get(ch, ch) for ch in word)
    return unicodedata.normalize('NFC', word)
