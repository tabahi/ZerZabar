"""Repairs of the German dictionary's readings (training/lexicon.py applies them to the lexicon).

Most rows of the dictionary (data/*/deu.tsv) were written by a letter-to-sound program that got some spellings wrong
everywhere: ei as e + i (Seite zəiːtə), a doubled letter as two consonants (stellen ʃtɛllən), ss as s + z (lassen
laszən), sch over a supposed word boundary as s + tsh (Mannschaft mannstshaft), and unstressed er before a vowel
as a lone glide (weitere vəiːtɐ̯ə), tion without its s (Position), iell as iel, and v as f (positive) or v (völlig), ie as i + schwa (diese),
short stressed tense vowels (steht), s for sch in a second stem (Innenstadt), a lost h (weshalb), and smaller ones. Stress is not repaired here: sources/own_readings.tsv has the frequent words.
"""
import re

CONS = 'bdfɡhjklmnŋprsʃtvxçzʒɾʁʀ'
_EI = re.compile('əʔ?([ˈˌ]?)(?:iː|ɪ|i)(?!ː)')
_NOT_EI = re.compile('be(?:inhalt|irr|impf|ind)|ge(?:irrt|impf|innt)')       # be- / ge- before a vowel
_DOUBLE = re.compile('([bdfɡklmnpstʃɾ])\\1')
_SCH = re.compile('sts(?:h|(?=[lmnɾv]))')
_ER_STRESSED = re.compile(f'(?<=[{CONS}])ˈɐ̯(?=[aeiouyøœɛɪɔʊʏəɑɐ])')
_ER = re.compile(f'(?<=[{CONS}])ˌ?ɐ̯(?=[aeiouyøœɛɪɔʊʏəɑɐ])')
_ER_END = re.compile(f'(?<=[{CONS}])(ˈ?)ɐ̯')
_IE = re.compile(f'(?<=[{CONS}])([ˈˌ]?)iə(?=[{CONS}])')
# a stressed schwa in the first syllable, or after ge-, be-, ver-: Bremen, gewesen. Later ones are endings
_SCHWA = re.compile(f'^((?:ʔ?ɛːɐ|fɛːɐ̯|[ɡb]ə)?[{CONS}ʔ]*)ˈə(?=[{CONS}]+[aeiouyøœɛɪɔʊʏəɑɐ])')
_ETT = re.compile('k([ˈˌ]?ɛt)')
_ST = re.compile('(?<!s)st(?:adt|ell|and|änd|ück|ein|ätig)')
_NOT_ST = re.compile('(?:kon|pa|ka|di)stell')
_H = {'halt': 'al[td]', 'halb': 'al[pb]', 'heim': 'a[eɪ]m', 'haus': 'a[oʊ][sz]', 'haft': 'aft', 'hof': 'oː?f', 'hin': 'ɪn'}
_TENSE = re.compile(f'ˈ([eiouyøɑ])(?=[{CONS}]|$)')                  # a stressed tense vowel is long: steht ʃteːt
_VER = re.compile('(?<=.)ver(?=[bdfgklmnprstwz])')
_NOT_VER = re.compile('(?:uni|kon|di|in|contro|kontro|per|ad|trans|sub|re|a)ver[st]|(?:pul|sil)ver')
_NOT_IE = re.compile('(?:präm|akt|famil|lin|stud|fol|mater|lil|tragöd|komöd|ser)ie$')
_HEIT = re.compile('(?<!sc)heit(?:s|en|lich.*)?$')


def repair(word, ipa):
    """The reading `ipa` of `word` (lower case) with the faults above put right."""
    s = ipa
    if 'ei' in word and not _NOT_EI.search(word):
        s = _EI.sub(r'\1aɪ', s)
    if 'ss' in word or 'ß' in word:
        s = s.replace('sz', 's')
    if 'sch' in word:
        s = _SCH.sub('ʃ', s)
    if word.startswith('durch'):
        s = re.sub('^(d[ˈˌ]?ʊɾ)ts', r'\1ç', s)
    if word.startswith('unterst'):
        s = re.sub('^(ʔ?[ˈˌ]?ʊnt[ˈˌ]?ɛɾ)st', r'\1ʃt', s)
    if 'er' in word:
        s = _ER.sub('əɾ', _ER_STRESSED.sub('ˈeːɾ', s))
        s = _ER_END.sub(r'\1ɐ', s)
    s = s.replace('əə', 'eː').replace('tz', 'ts')                               # Schnee, Staatsanwalt
    if 'ie' in word and not word.endswith('ien'):
        s = _IE.sub(r'\1iː', s)                                                 # bieten
    if 'enz' in word:
        s = s.replace('ents', 'ɛnts')
    s = _SCHWA.sub(r'\1ˈeː', s)
    if 'ett' in word and not re.search('[kcg]h?ett|quett', word):
        s = _ETT.sub(r'\1', s)                                                  # Wetter vkɛtɐ
    if _ST.search(word) and not _NOT_ST.search(word):
        s = re.sub('s(?=t[ˈˌ]?(?:at|ɛl|an[td]|ɛn[td]|ʏk|a[eɪ]n|ɛːtɪ))', 'ʃ', s)   # Baustelle: st of a stem is ʃt
    for stem, sound in _H.items():                                              # h of a second stem: weshalb
        if 'h' not in s and len(re.findall(f'(?<=[^cstp]){stem}|(?<=[^c][st]){stem}', word)) == word.count(stem) == 1 \
                and len(re.findall(sound, s)) == 1:
            s = re.sub(f'([ˈˌ]?)({sound})', r'h\1\2', s)
    if re.search('spr(?:[uüeaiä]ch|[uüia]ng)', word):
        s = re.sub('(?<=[nɾɐkt])s(?=pɾ)', 'ʃ', s)                               # Widerspruch
    s = re.sub('(?<=[nlɾ])x', 'ç', s)                                           # manche, solche, durch
    if 'fürch' in word:
        s = s.replace('ʏɾts', 'ʏɾç')
    if 'sam' in word and 'sal' not in word and 'saal' not in word:
        s = s.replace('zaːl', 'zaːm')                                           # gemeinsame
    if _VER.search(word) and not _NOT_VER.search(word):
        s = re.sub('(?<=.)v([ˈˌ]?)ɛɾ(?=[bdfɡklmnpɾstvz])', r'f\1ɛɐ̯', s)           # Körperverletzung
    if word.startswith(('verbr', 'verbl')):
        s = re.sub('^vɛɾp', 'fɛɐ̯b', s)
    if word.endswith('ie') and not _NOT_IE.search(word):
        s = re.sub('(?<!ˈ)iːjə$', 'i̯ə', re.sub('ˈiːjə$', 'ˈiː', s))              # Industrie; Serie
    if word.endswith('en') and not word.endswith(('ehen', 'een')):
        s = re.sub('ˌeːn$', 'ən', s)                                            # ehemaligen
    if re.search('e[nlr]?$', word):
        s = re.sub('(?<=[^ˈˌ])e(?=[nl]?$)', 'ə', s)                             # gute, verlieren, Himmel
    if 'ˈɑnt' not in s or re.search('ah|plan', word):                           # not Kante, Mandant
        s = _TENSE.sub(r'ˈ\1ː', s)
    if _HEIT.search(word):                                                      # Krankheit kɾaŋkaɪt
        s = re.sub('(?<![hˈˌ])([ˈˌ]?a[ɪe]t(?:s|ən|lɪç.*|))$', r'h\1', s)
    if 'tion' in word:
        s = re.sub('(?<!s)tĭ', 'tsĭ', s)                                        # Position, Tradition
    if 'iell' in word:
        s = s.replace('iːll', 'ĭɛll')                                           # finanziell: not -iel-
    if re.search('iv[aeiou]', word) and not re.search('if|ief', word):
        s = re.sub('(?<=i)(ː?)f(?=[aeiouyøœɛɪɔʊʏəɑɐˈˌ])', r'\1v', s)                # positive: v between vowels
    if 'voll' in word or 'völl' in word:
        s = re.sub('v(?=[ˈˌ]?[ɔœ]l)', 'f', s)                                    # voll, völlig
    return _DOUBLE.sub(r'\1', s)
