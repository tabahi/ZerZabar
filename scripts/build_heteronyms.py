"""Build zerzabar/mappings/heteronyms.tsv: English words whose reading depends on their part of speech.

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
lives uses house'''.split()

# Words (and plural forms) read as the verb when no cue is found: the verb is the common reading.
VERB_DEFAULT = {'refuse', 'produce', 'convert', 'reject', 'combine', 'learned'}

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
    ('lives', 'noun'): 'ɫˈaɪvz', ('lives', 'verb'): 'ɫˈɪvz',
    ('uses', 'noun'): 'jˈusəz', ('uses', 'verb'): 'jˈuzəz',
    ('house', 'noun'): 'hˈaʊs', ('house', 'verb'): 'hˈaʊz',
    ('houses', 'noun'): 'hˈaʊsɪz', ('houses', 'verb'): 'hˈaʊzɪz',
    ('learned', 'noun'): 'ɫɝnˈɪd', ('learned', 'verb'): 'ɫɝnd', ('learned', 'past'): 'ɫɝnd',
}
# Matches the matcher gets wrong (checked by eye): (word, sense) -> ipa.
FIX = {
    ('desert', 'verb'): 'dɪzɝt',
    ('alternate', 'noun'): 'ˈɔɫtɝnət',
}

# Words whose readings differ by meaning, which no cue can tell: (word, default reading, (name, other reading)).
# Read as the default unless the user picks another (word^2); listing them makes them known heteronyms (warnings).
MEANING = [('lead', 'ɫˈid', ('metal', 'ɫˈɛd')), ('bass', 'bˈeɪs', ('fish', 'bˈæs')), ('tear', 'tˈɛɹ', ('cry', 'tˈɪɹ')),
           ('tears', 'tˈɛɹz', ('cry', 'tˈɪɹz')), ('minute', 'mˈɪnət', ('tiny', 'maɪnˈut')),
           ('polish', 'pˈɑɫɪʃ', ('nation', 'pˈoʊɫɪʃ')), ('sow', 'sˈoʊ', ('pig', 'sˈaʊ')), ('bow', 'bˈoʊ', ('bend', 'bˈaʊ'))]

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
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('# English heteronyms: lang, word, sense, ipa. Built by scripts/build_heteronyms.py from eSpeak NG (GPL-3.0-or-later).\n'
                '# sense: noun, verb, past, default (no cue found; noun when absent). ipa: a lexicon variant (or encoded like a pin).\n')
        f.write('\n'.join(rows) + '\n')
    print(f'{len(rows)} rows -> {a.out}')
    for w in warn:
        print('check:', w)


if __name__ == '__main__':
    main()
