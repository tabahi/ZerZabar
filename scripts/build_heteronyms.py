"""Build zerzabar/mappings/heteronyms.tsv: words whose reading depends on their part of speech or meaning (en, fr, ur, zh, ru).

    bash scripts/build_espeak.sh                 # the pinned eSpeak NG, once
    python scripts/build_heteronyms.py [--model tmp/checkpoints/latin/v001_latin_g.pt]

Which words, and what noun / verb / past readings they have, comes from eSpeak NG's English rules (GPL-3.0-or-later,
like this package; see NOTICE.md): the word is read after "the" (noun), "to" (verb) and "had" (past), and each of the three
readings is matched to the variant of the English lexicon that is closest to it (same stress position, fewest sound
differences). The table therefore selects between readings the lexicon already has, in the lexicon's own notation, and
is checked against it (`python -m zerzabar.heteronyms MODEL.pt`). A reading the lexicon lacks is written by hand in
EXTRA, and goes through the same label pipeline as a pin.

Columns: lang, word, sense, ipa. Senses: noun, verb, past, default (the usual reading; else noun), and for
MEANING words a name that no cue selects.
The word list and the choices below were reviewed by hand: eSpeak's carriers are right for most words, not all.

French uses no eSpeak NG data. Its words are listed by hand (FRENCH), except two regular families taken from the
French lexicon: -ent (adjective or noun ɑ̃, plural verb silent) and -tions (noun sjɔ̃, "nous ...tions" tjɔ̃).
Urdu, Mandarin and Russian are listed by hand too (URDU, MANDARIN, RUSSIAN); the default readings are also in sources/own_readings.tsv, because a heteronym
must be in the lexicon to be looked up here.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ESPEAK = os.path.join(ROOT, 'tmp', 'espeak-ng', 'install')
OUT = os.path.join(ROOT, 'zerzabar', 'mappings', 'heteronyms.tsv')

# Words that eSpeak NG's en_list marks $verb / $noun / $past and whose readings are a clean noun/verb (or past) split.
# Left out on purpose: tear, bow (noun readings are ambiguous), upset (the adjective is the common reading), insert,
# perfect, permit, pervert, consort, concert (no useful verb sense), finance, entrance, envelope.
WORDS = '''abstract abuse alternate appropriate approximate attribute close compound conduct conflict console construct
content contest contract contrast convert convict coordinate defect degenerate deliberate desert digest dove elaborate
escort estimate exploit extract graduate implant incense increase live moderate object present produce progress project
protest read rebel recall record refund refuse separate subordinate suspect torment transport update upgrade use wind
wound learned excuse advocate delegate duplicate insult import reject subject discount decrease impact combine
lives uses house excuses misuse misuses reuse'''.split()

# Words (and plural forms) read as the verb when no cue is found: the verb is the common reading.
VERB_DEFAULT = {'refuse', 'produce', 'convert', 'reject', 'combine', 'learned', 'live'}

# Words with a past-participle sense, and the senses of those words that are not eSpeak's.
PAST_WORDS = {'read', 'wound', 'dove', 'learned', 'content'}
NO_VERB = {'content'}           # "to content" is rare; "access to content" is not

# Readings written by hand (in the lexicon's notation): the lexicon lacks them, or eSpeak has no rule for the word.
# (word, sense) -> ipa. Entries whose IPA is not a lexicon variant are encoded like a pin.
EXTRA = {
    ('excuse', 'noun'): 'ɪkskjˈus', ('excuse', 'verb'): 'ɪkskjˈuz',
    ('advocate', 'noun'): 'ˈædvəkət', ('advocate', 'verb'): 'ˈædvəkˌeɪt',
    ('delegate', 'noun'): 'dˈɛɫəɡət', ('delegate', 'verb'): 'dˈɛɫəɡˌeɪt',
    ('duplicate', 'noun'): 'dˈupɫəkət', ('duplicate', 'verb'): 'dˈupɫəkˌeɪt',
    ('insult', 'noun'): 'ˈɪnsˌəɫt', ('insult', 'verb'): 'ˌɪnsˈəɫt',
    ('import', 'noun'): 'ˈɪmpˌɔɹt', ('import', 'verb'): 'ˌɪmpˈɔɹt',
    ('reject', 'noun'): 'ɹˈidʒɛkt', ('reject', 'verb'): 'ɹɪdʒˈɛkt',
    ('subject', 'noun'): 'sˈəbdʒɪkt', ('subject', 'verb'): 'səbdʒˈɛkt',
    ('discount', 'noun'): 'dˈɪskaʊnt', ('discount', 'verb'): 'dɪskˈaʊnt',
    ('decrease', 'noun'): 'dˈikɹˌis', ('decrease', 'verb'): 'dɪkɹˈis',
    ('impact', 'noun'): 'ˈɪmpækt', ('impact', 'verb'): 'ˌɪmpˈækt',
    ('combine', 'noun'): 'kˈɑmbaɪn', ('combine', 'verb'): 'kəmbˈaɪn',
    ('excuses', 'noun'): 'ɪkskjˈusɪz', ('excuses', 'verb'): 'ɪkskjˈuzɪz',
    ('misuse', 'noun'): 'mɪsjˈus', ('misuse', 'verb'): 'mɪsjˈuz',
    ('misuses', 'noun'): 'mɪsjˈusɪz', ('misuses', 'verb'): 'mɪsjˈuzɪz',
    ('reuse', 'noun'): 'ɹijˈus', ('reuse', 'verb'): 'ɹijˈuz',
    ('lives', 'noun'): 'ɫˈaɪvz', ('lives', 'verb'): 'ɫˈɪvz',
    ('uses', 'noun'): 'jˈusəz', ('uses', 'verb'): 'jˈuzəz',
    ('house', 'noun'): 'hˈaʊs', ('house', 'verb'): 'hˈaʊz',
    ('learned', 'noun'): 'ɫɝnˈɪd', ('learned', 'verb'): 'ɫɝnd', ('learned', 'past'): 'ɫɝnd',
}
# One reading, noun and verb alike, where the lexicon lists another first: word -> ipa.
ONE_READING = {'houses': 'hˈaʊzɪz'}
# Matches the matcher gets wrong (checked by eye): (word, sense) -> ipa.
FIX = {
    ('desert', 'verb'): 'dɪzɝt',
    ('alternate', 'noun'): 'ˈɔɫtɝnət',
}

# Words whose readings differ by meaning, which no cue can tell: (word, default reading, (name, other reading)).
# Read as the default unless the user picks another (word^2); listing them makes them known heteronyms (warnings).
MEANING = [('lead', 'ɫˈid', ('metal', 'ɫˈɛd')), ('bass', 'bˈeɪs', ('fish', 'bˈæs')), ('tear', 'tˈɛɹ', ('cry', 'tˈɪɹ')),
           ('tears', 'tˈɪɹz', ('rip', 'tˈɛɹz')), ('minute', 'mˈɪnət', ('tiny', 'maɪnˈut')),
           ('polish', 'pˈɑɫɪʃ', ('nation', 'pˈoʊɫɪʃ')), ('sow', 'sˈoʊ', ('pig', 'sˈaʊ')), ('bow', 'bˈoʊ', ('bend', 'bˈaʊ'))]

# French: word -> (default sense, {sense: reading}). What each sense means: WORD_SENSES['fr'] in heteronyms.py.
FRENCH = {
    'est': ('default', {'default': 'ɛ', 'east': 'ɛst'}),
    'fils': ('default', {'default': 'fis', 'thread': 'fil'}),
    'couvent': ('noun', {'noun': 'kuvɑ̃', 'verb': 'kuv'}),
    'convient': ('default', {'default': 'kɔ̃vjɛ̃', 'invite': 'kɔ̃vi'}),
    'plus': ('default', {'default': 'ply', 'more': 'plys'}),
    'tous': ('default', {'default': 'tu', 'pronoun': 'tus'}),
    'sens': ('default', {'default': 'sɑ̃s', 'feel': 'sɑ̃'}),
    'os': ('default', {'default': 'ɔs', 'plural': 'o'}),
    'as': ('default', {'default': 'a', 'ace': 'as'}),
    'vis': ('default', {'default': 'vi', 'screw': 'vis'}),
    'lis': ('default', {'default': 'li', 'lily': 'lis'}),
    'jet': ('default', {'default': 'ʒɛ', 'plane': 'dʒɛt'}),
    'cacher': ('default', {'default': 'kaʃe', 'kosher': 'kaʃɛʁ'}),
    'reporter': ('verb', {'noun': 'ʁəpɔʁtɛʁ', 'verb': 'ʁəpɔʁte'}),
    'supporter': ('verb', {'noun': 'sypɔʁtɛʁ', 'verb': 'sypɔʁte'}),
    'manager': ('noun', {'noun': 'manadʒœʁ', 'verb': 'manadʒe'}),
    'scanner': ('noun', {'noun': 'skanɛʁ', 'verb': 'skane'}),
}
# -ent words more common as the verb than as the adjective or noun
FR_VERB_DEFAULT = {'coïncident', 'convergent', 'divergent', 'ferment', 'pressent'}


# Urdu: word -> (usual reading, (sense, another reading), ...). What each means: WORD_SENSES['ur'] in heteronyms.py.
# میں (in / I) is missing: the abjad group has no token for the ɛ̃ of "I". اس and ان (this / that) are missing: the
# sentence rarely tells.
URDU = {
    'کیا': ('kɪjˈaː', ('what', 'kjˈaː')),
    'ہوا': ('hʊˈaː', ('air', 'həʋˈaː')),
    'رہا': ('rˈʌhaː', ('free', 'rɪhˈaː')),
    'دور': ('dˈɔːr', ('far', 'dˈuːr')),
    'ملک': ('mˈʊlk', ('name', 'mˈʌlɪk')),
    'قسم': ('qˈɪsm', ('oath', 'qˈʌsəm')),
    'چین': ('cˈiːn', ('peace', 'cˈɛːn')),
    'علم': ('ˈɪlm', ('flag', 'ˈʌləm')),
    'عالم': ('ˈaːləm', ('scholar', 'ˈaːlɪm')),
    'سر': ('sˈʌr', ('note', 'sˈʊr')),
    'ملا': ('mˈɪlaː', ('cleric', 'mˈʊlːaː')),
    'میل': ('mˈeːl', ('mile', 'mˈiːl'), ('dirt', 'mˈɛːl')),
    'پیر': ('pˈiːr', ('foot', 'pˈɛːr')),
    'پل': ('pˈʊl', ('moment', 'pˈʌl')),
    'بل': ('bˈɪl', ('twist', 'bˈʌl')),
    'سن': ('sˈʌn', ('listen', 'sˈʊn')),
    'ترک': ('tˈʊrk', ('quit', 'tˈʌrk')),
    'سکے': ('sˈʌkeː', ('coins', 'sˈɪkːeː')),
    'بن': ('bˈʌn', ('son', 'bˈɪn')),
    'بنا': ('bˈʌnaː', ('basis', 'bɪnˈaː')),
    'حسن': ('hˈʌsən', ('beauty', 'hˈʊsn')),
    'حسین': ('hʊsˈɛːn', ('beautiful', 'həsˈiːn')),
    'شکر': ('ʃˈʊkr', ('sugar', 'ʃˈʌkər')),
}

# Mandarin, the same in both scripts except for the characters of HANT (None: not a heteronym there)
MANDARIN = {
    '长': ('ʈʂʰɑŋ˧˥', ('elder', 'd͡ʐɑŋ˨˩˦')),
    '为': ('weɪ˧˥', ('for', 'weɪ˥˩')),
    '得': ('dɤ˧', ('get', 'dɤ˧˥')),
    '地': ('dɤ˧', ('ground', 'di˥˩')),
    '行': ('ɕɪŋ˧˥', ('trade', 'xɑŋ˧˥')),
    '还': ('xaɪ˧˥', ('return', 'xwan˧˥')),
    '重': ('d͡ʐʊŋ˥˩', ('again', 'ʈʂʰʊŋ˧˥')),
    '都': ('doʊ˥˥', ('capital', 'du˥˥')),
    '应': ('ɪŋ˥˥', ('respond', 'ɪŋ˥˩')),
    '只': ('d͡ʐɚ˨˩˦', ('measure', 'd͡ʐɚ˥˥')),
    '干': ('ɡan˥˩', ('dry', 'ɡan˥˥')),
    '难': ('nan˧˥', ('disaster', 'nan˥˩')),
    '处': ('ʈʂʰu˥˩', ('handle', 'ʈʂʰu˨˩˦')),
    '调': ('djɑʊ˥˩', ('adjust', 'tʰjɑʊ˧˥')),
    '朝': ('ʈʂʰɑʊ˧˥', ('morning', 'd͡ʐɑʊ˥˥')),
    '藏': ('tsʰɑŋ˧˥', ('tibet', 'd͡zɑŋ˥˩')),
    '率': ('ly˥˩', ('lead', 'ʂuaɪ˥˩')),
    '数': ('ʂu˥˩', ('count', 'ʂu˨˩˦')),
    '假': ('d͡ʑja˨˩˦', ('holiday', 'd͡ʑja˥˩')),
    '乐': ('lɤ˥˩', ('music', 'ɥœ˥˩')),
    '弹': ('dan˥˩', ('play', 'tʰan˧˥')),
}
HANT = {'长': '長', '为': '為', '还': '還', '应': '應', '只': None, '干': None, '难': '難', '处': '處', '调': '調', '数': '數',
        '乐': '樂', '弹': '彈'}

# Russian, the usual reading first: word -> ((sense, reading), (sense, the other reading)). The stress is not written, but
# vowel reduction tells the readings apart. Most pairs are nouns whose genitive singular (sg) is spelled like the plural (pl).
# What the other senses mean: WORD_SENSES['ru'] in heteronyms.py.
RUSSIAN = {
    'страны': (('sg', 'strɐnɨ'), ('pl', 'stranɨ')),
    'стороны': (('sg', 'stərɐnɨ'), ('pl', 'storənɨ')),
    'города': (('sg', 'ɡorədə'), ('pl', 'ɡərɐda')),
    'войны': (('sg', 'vɐjnɨ'), ('pl', 'vojnɨ')),
    'воды': (('sg', 'vɐdɨ'), ('pl', 'vodɨ')),
    'главы': (('sg', 'ɡɫɐvɨ'), ('pl', 'ɡɫavɨ')),
    'места': (('sg', 'mʲestə'), ('pl', 'mʲɪsta')),
    'дела': (('sg', 'dʲeɫə'), ('pl', 'dʲɪɫa')),
    'семьи': (('sg', 'sʲɪmʲji'), ('pl', 'sʲemʲjɪ')),
    'земли': (('sg', 'zʲɪmlʲi'), ('pl', 'zʲemlʲɪ')),
    'реки': (('sg', 'rʲɪkʲi'), ('pl', 'rʲekʲɪ')),
    'головы': (('sg', 'ɡəɫɐvɨ'), ('pl', 'ɡoɫəvɨ')),
    'тела': (('sg', 'tʲeɫə'), ('pl', 'tʲɪɫa')),
    'моря': (('sg', 'morʲə'), ('pl', 'mɐrʲa')),
    'сердца': (('sg', 'sʲert͡sə'), ('pl', 'sʲɪrt͡sa')),
    'леса': (('sg', 'lʲesə'), ('pl', 'lʲɪsa')),
    'поля': (('sg', 'polʲə'), ('pl', 'pɐlʲa')),
    'края': (('sg', 'krajə'), ('pl', 'krɐja')),
    'поезда': (('sg', 'pojɪzdə'), ('pl', 'pəjɪzda')),
    'мастера': (('sg', 'masʲtʲɪrə'), ('pl', 'məsʲtʲɪra')),
    'учителя': (('sg', 'ʊt͡ɕitʲɪlʲə'), ('pl', 'ʊt͡ɕɪtʲɪlʲa')),
    'острова': (('sg', 'ostrəvə'), ('pl', 'ɐstrɐva')),
    'берега': (('sg', 'bʲerʲɪɡə'), ('pl', 'bʲɪrʲɪɡa')),
    'травы': (('sg', 'trɐvɨ'), ('pl', 'travɨ')),
    'полосы': (('sg', 'pəɫɐsɨ'), ('pl', 'poɫəsɨ')),
    'директора': (('sg', 'dʲɪrʲektərə'), ('pl', 'dʲɪrʲɪktɐra')),
    'паспорта': (('sg', 'paspərtə'), ('pl', 'pəspɐrta')),
    'доктора': (('sg', 'doktərə'), ('pl', 'dəktɐra')),
    'профессора': (('sg', 'prɐfʲesərə'), ('pl', 'prəfʲɪsɐra')),
    'души': (('sg', 'dʊʂɨ'), ('pl', 'duʂɨ')),
    'корпуса': (('sg', 'korpʊsə'), ('pl', 'kərpʊsa')),
    'цвета': (('sg', 't͡svʲetə'), ('pl', 't͡svʲɪta')),
    'ордена': (('sg', 'ordʲɪnə'), ('pl', 'ɐrdʲɪna')),
    'округа': (('sg', 'okrʊɡə'), ('pl', 'ɐkrʊɡa')),
    'века': (('sg', 'vʲekə'), ('pl', 'vʲɪka')),
    'села': (('sg', 'sʲɪɫa'), ('pl', 'sʲɵɫə')),
    'числа': (('sg', 't͡ɕɪsɫa'), ('pl', 't͡ɕisɫə')),
    'сестры': (('sg', 'sʲɪstrɨ'), ('pl', 'sʲɵstrɨ')),
    'жены': (('sg', 'ʐɨnɨ'), ('pl', 'ʐonɨ')),
    'озера': (('sg', 'ozʲɪrə'), ('pl', 'ɐzʲɵrə')),
    'слова': (('pl', 'sɫɐva'), ('sg', 'sɫovə')),
    'цены': (('pl', 't͡sɛnɨ'), ('sg', 't͡sɨnɨ')),
    'права': (('pl', 'prɐva'), ('sg', 'pravə')),
    'лица': (('pl', 'lʲit͡sə'), ('sg', 'lʲɪt͡sa')),
    'руки': (('pl', 'rukʲɪ'), ('sg', 'rʊkʲi')),
    'ноги': (('pl', 'noɡʲɪ'), ('sg', 'nɐɡʲi')),
    'окна': (('pl', 'oknə'), ('sg', 'ɐkna')),
    'глаза': (('pl', 'ɡɫɐza'), ('sg', 'ɡɫazə')),
    'голоса': (('pl', 'ɡəɫɐsa'), ('sg', 'ɡoɫəsə')),
    'номера': (('pl', 'nəmʲɪra'), ('sg', 'nomʲɪrə')),
    'письма': (('pl', 'pʲisʲmə'), ('sg', 'pʲɪsʲma')),
    'стены': (('pl', 'sʲtʲenɨ'), ('sg', 'sʲtʲɪnɨ')),
    'волны': (('pl', 'voɫnɨ'), ('sg', 'vɐɫnɨ')),
    'горы': (('pl', 'ɡorɨ'), ('sg', 'ɡɐrɨ')),
    'войска': (('pl', 'vɐjska'), ('sg', 'vojskə')),
    'игры': (('pl', 'iɡrɨ'), ('sg', 'ɪɡrɨ')),
    'грозы': (('pl', 'ɡrozɨ'), ('sg', 'ɡrɐzɨ')),
    'свечи': (('pl', 'svʲet͡ɕɪ'), ('sg', 'svʲɪt͡ɕi')),
    'яйца': (('pl', 'jæjt͡sə'), ('sg', 'jɪjt͡sa')),
    'адреса': (('pl', 'ɐdrʲɪsa'), ('sg', 'adrʲɪsə')),
    'пятна': (('pl', 'pʲatnə'), ('sg', 'pʲɪtna')),
    'кольца': (('pl', 'kolʲt͡sə'), ('sg', 'kɐlʲt͡sa')),
    'доски': (('pl', 'doskʲɪ'), ('sg', 'dɐskʲi')),
    'сорта': (('pl', 'sɐrta'), ('sg', 'sortə')),
    'звезды': (('pl', 'zvʲɵzdɨ'), ('sg', 'zvʲɪzdɨ')),
    'счета': (('pl', 'ɕːɪta'), ('sg', 'ɕːɵtə')),
    'все': (('all', 'fsʲe'), ('everything', 'fsʲɵ')),
    'дома': (('default', 'domə'), ('houses', 'dɐma')),
    'стоит': (('cost', 'stoɪt'), ('stand', 'stɐit')),
    'стоят': (('stand', 'stɐjat'), ('cost', 'stojət')),
    'среду': (('wednesday', 'srʲedʊ'), ('environment', 'srʲɪdu')),
    'вести': (('lead', 'vʲɪsʲtʲi'), ('news', 'vʲesʲtʲɪ')),
    'связи': (('default', 'svʲɪzʲi'), ('links', 'svʲæzʲɪ')),
    'начала': (('noun', 'nɐt͡ɕaɫə'), ('verb', 'nət͡ɕɪɫa')),
    'начало': (('noun', 'nɐt͡ɕaɫə'), ('verb', 'nat͡ɕɪɫə')),
    'потом': (('then', 'pɐtom'), ('sweat', 'potəm')),
    'часа': (('number', 't͡ɕɪsa'), ('hour', 't͡ɕasə')),
    'дорогой': (('dear', 'dərɐɡoj'), ('road', 'dɐroɡəj')),
    'дороги': (('road', 'dɐroɡʲɪ'), ('dear', 'dorəɡʲɪ')),
    'белок': (('protein', 'bʲɪɫok'), ('squirrel', 'bʲeɫək')),
    'белка': (('protein', 'bʲɪɫka'), ('squirrel', 'bʲeɫkə')),
    'белки': (('protein', 'bʲɪɫkʲi'), ('squirrel', 'bʲeɫkʲɪ')),
    'полка': (('regiment', 'pɐɫka'), ('shelf', 'poɫkə')),
    'полки': (('shelf', 'poɫkʲɪ'), ('regiment', 'pɐɫkʲi')),
    'замок': (('castle', 'zamək'), ('lock', 'zɐmok')),
    'замка': (('castle', 'zamkə'), ('lock', 'zɐmka')),
    'замки': (('castle', 'zamkʲɪ'), ('lock', 'zɐmkʲi')),
    'мука': (('flour', 'mʊka'), ('torment', 'mukə')),
    'муки': (('flour', 'mʊkʲi'), ('torment', 'mukʲɪ')),
    'муку': (('flour', 'mʊku'), ('torment', 'mukʊ')),
    'орган': (('body', 'orɡən'), ('music', 'ɐrɡan')),
    'атлас': (('maps', 'atɫəs'), ('satin', 'ɐtɫas')),
    'хлопок': (('cotton', 'xɫopək'), ('clap', 'xɫɐpok')),
    'духи': (('perfume', 'dʊxʲi'), ('spirits', 'duxʲɪ')),
    'село': (('village', 'sʲɪɫo'), ('sat', 'sʲeɫə')),
    'сорок': (('forty', 'sorək'), ('magpies', 'sɐrok')),
    'плачу': (('pay', 'pɫɐt͡ɕu'), ('cry', 'pɫat͡ɕʊ')),
    'кружки': (('mug', 'kruʂkʲɪ'), ('circle', 'krʊʂkʲi')),
    'стрелки': (('arrow', 'strʲeɫkʲɪ'), ('shooter', 'strʲɪɫkʲi')),
    'трусы': (('pants', 'trʊsɨ'), ('cowards', 'trusɨ')),
    'целую': (('whole', 't͡sɛɫʊjʊ'), ('kiss', 't͡sɨɫujʊ')),
    'мою': (('my', 'mɐju'), ('wash', 'mojʊ')),
}


def french(m):
    """-> the French rows."""
    words = {w: (d, dict(s)) for w, (d, s) in FRENCH.items()}
    for w in sorted(m.lexicon.words('fr')):
        v = [m.vocab.to_ipa(x) for x in m.lexicon.get(w, 'fr')]
        if len(v) < 2 or w in words:
            continue
        if w.endswith('ent'):
            pair = [(n, x) for n in v for x in v if n == x + 'ɑ̃']          # (adjective, verb)
        elif w.endswith('tions'):
            pair = [(n, x) for n in v for x in v if n.endswith('sjɔ̃') and x == n[:-len('sjɔ̃')] + 'tjɔ̃']
        else:
            continue
        if pair:
            noun, verb = pair[0]
            words[w] = ('verb' if w in FR_VERB_DEFAULT else 'noun', {'noun': noun, 'verb': verb})
    rows = []
    for w, (default, senses) in sorted(words.items()):
        rows += [f'fr\t{w}\t{s}\t{ipa}' for s, ipa in senses.items()]
        if default not in ('default', 'noun'):                              # noun is the default when none is named
            rows.append(f'fr\t{w}\tdefault\t{senses[default]}')
    return rows


VOWELS = set('aeiouæɑɒɔəɛɪʊʌɐɝɚɜᵻy')
REPL = [('ˈ', ''), ('ˌ', ''), ('ː', ''), ('ˑ', ''), ('ᵻ', 'ɪ'), ('ɐ', 'ə'), ('ʌ', 'ə'), ('ɚ', 'ɝ'), ('ɜ', 'ɝ'),
        ('l', 'ɫ'), ('g', 'ɡ'), ('ɝɹ', 'ɝ'), ('əɹ', 'ɝ')]


def plural(w):
    return w + ('es' if w.endswith(('s', 'x', 'ch', 'sh', 'z')) else 's')


def esp(text):
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(ESPEAK, 'lib'),
               ESPEAK_DATA_PATH=os.path.join(ESPEAK, 'share', 'espeak-ng-data'))
    out = subprocess.run([os.path.join(ESPEAK, 'bin', 'espeak-ng'), '-q', '--ipa', '-v', 'en-us', text],
                         capture_output=True, text=True, env=env).stdout.split()
    return out[-1] if out else ''


def norm(s):
    for a, b in REPL:
        s = s.replace(a, b)
    return s


def stress_pos(s):
    k, prev = 0, False
    for ch in s:
        if ch == 'ˈ':
            return k
        v = ch in VOWELS
        k += v and not prev
        prev = v
    return -1


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[:], i
        for j, y in enumerate(b, 1):
            d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (x != y))
    return d[-1]


def closest(e, variants):
    return min((lev(norm(e), norm(v)) + 3 * (stress_pos(e) != stress_pos(v)), v) for v in variants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(ROOT, 'tmp', 'checkpoints', 'latin', 'v001_latin_g.pt'))
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    from zerzabar.group_model import GroupModel
    m = GroupModel.load(a.model)
    rows, warn = [], []
    plurals = {plural(w) for w in WORDS if w not in ('lives', 'uses', 'learned', 'read', 'wound', 'dove', 'content')}
    for form in WORDS + sorted(plurals - set(WORDS)):
        if form in ONE_READING:
            rows.append(f'en\t{form}\tdefault\t{ONE_READING[form]}')
            continue
        lex = m.lexicon.get(form, 'en')
        variants = [m.vocab.to_ipa(v) for v in lex] if lex else []
        got = {}
        for sense in ('noun', 'verb', 'past'):
            if (form, sense) in EXTRA:
                got[sense] = EXTRA[form, sense]
            elif (form, sense) in FIX:
                got[sense] = FIX[form, sense]
            elif variants:
                carrier = {'noun': 'the ', 'verb': 'he ' if form in plurals else 'to ', 'past': 'had '}[sense]
                score, v = closest(esp(carrier + form), variants)
                got[sense] = v
                if score > 1:
                    warn.append(f'{form} {sense}: {v} (score {score}) among {variants}')
        if form in NO_VERB:
            got.pop('verb', None)
        if form not in PAST_WORDS:
            got.pop('past', None)
        if len(set(got.values())) < 2:
            continue
        if form in VERB_DEFAULT:
            got['default'] = got['verb']
        for sense in ('noun', 'verb', 'past', 'default'):
            if sense in got:
                rows.append(f'en\t{form}\t{sense}\t{got[sense]}')
    for word, default, (name, other) in MEANING:
        rows += [f'en\t{word}\tdefault\t{default}', f'en\t{word}\t{name}\t{other}']
    rows += french(m)
    for word, (default, *others) in URDU.items():
        rows += [f'ur\t{word}\tdefault\t{default}', *(f'ur\t{word}\t{name}\t{ipa}' for name, ipa in others)]
    for word, senses in RUSSIAN.items():
        rows += [f'ru\t{word}\t{s}\t{ipa}' for s, ipa in senses]
    for lang, names in (('zh', {}), ('zh-Hant', HANT)):
        for word, (default, (name, other)) in MANDARIN.items():
            word = names.get(word, word)
            if word:
                rows += [f'{lang}\t{word}\tdefault\t{default}', f'{lang}\t{word}\t{name}\t{other}']
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('# Heteronyms: lang, word, sense, ipa. Built by scripts/build_heteronyms.py; en from eSpeak NG (GPL-3.0-or-later).\n'
                '# sense: noun, verb, past, default (no cue found; noun when absent). ipa: a lexicon variant (or encoded like a pin).\n')
        f.write('\n'.join(rows) + '\n')
    print(f'{len(rows)} rows -> {a.out}')
    for w in warn:
        print('check:', w)


if __name__ == '__main__':
    main()
