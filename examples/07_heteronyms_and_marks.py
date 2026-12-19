"""Heteronyms (picked by hand, or by a language model), and marks for stress, length and tone.

    python examples/07_heteronyms_and_marks.py [--auto]      # --auto: see the README for what it installs
"""
import sys

import zerzabar

g = zerzabar.G2P(heteronyms_auto='--auto' in sys.argv, heteronyms_warn=False)

print('-- English heteronyms')
for text in ['I have read it.', 'I want to read it.', 'They will record a new record.',
             'He will present the present.', 'They refuse to take out the refuse.']:
    r = g.phonemize(text, 'en')
    print(f'{text:40} {" ".join(r.ipa)}')
    for h in r.heteronyms:
        print(f'{"":6}{h["word"]}: reading {h["reading"]} of {h["readings"]}, by {h["by"]}')

print('\n-- picking a reading, or giving the sounds')
print('variants of "lead":', g.variants('lead', 'en'))
for word in ['lead', 'lead^2', '[[ˈɡɪf]]']:
    print(f'{word:12} {g.ipa(word, "en")}')

print('\n-- ! stresses the letter after it, ~ lengthens the letter before it, =N sets a tone')
for lang, plain, marked in [('en', 'record', 're!cord'), ('fr', 'maison', 'mai!son'), ('es', 'casa', 'cas!a'),
                            ('de', 'bauen', 'bau~en'), ('ru', 'молоко', 'молок!о'), ('ar', 'كتب', 'ك!تب'),
                            ('ur', 'کتاب', 'ک!تاب'), ('zh', '妈', '妈=214'), ('vi', 'ma', 'ma=35')]:
    print(f'{lang:3} {plain:8} {g.ipa(plain, lang):12} {marked:10} {g.ipa(marked, lang)}')

print('\n-- the layers change with the IPA')
r = g.phonemize('re!cord', 'en')
print(r.phonemes, r.stress)
