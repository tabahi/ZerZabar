"""Sentence -> phoneme layers (zerzabar.G2P) -> gold inventory -> local language-group tokens.

    python examples/01_phonemize_sentence.py

The phonemes come out as the language group's tokens with stress, length and tone
layers, and as indices into the gold inventory. A downstream task reading
.gs.json files reads `gold_ph` and calls `to_local` to get back to the group's tokens.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import zerzabar
from zerzabar import lang_group_inventory as LGI
from zerzabar import phoneme_inventory_gold as PI

G = zerzabar.G2P()

# 1. One sentence, in full. `lang` is always a single BCP 47 code; 'pt-BR' and
#    bare 'pt' (European) are different languages of the latin model.
d = G.phonemize('uma parceria', 'pt-BR').to_dict()
for k, v in d.items():
    print('%-14s %s' % (k, v))

# Every index comes with the size of the space it indexes.
assert all(0 <= t < d['n_tones'] for t in d['tone'])
assert all(0 <= s < d['n_stresses'] for s in d['stress'])
assert all(0 <= n < d['n_lengths'] for n in d['length'])
assert all(0 <= i < d['n_gold_ph'] for i in d['gold_ph'])
assert all(0 <= g < d['n_gold_phg'] for g in d['gold_phg'])

# 2. Gold indices -> the local tokens of the language's language group.
t = LGI.to_local(d['gold_ph'], 'pt-BR', d['gold_ph_count'])
print()
for k, v in t.items():
    print('%-16s %s' % (k, v))
print('decoded          %s' % LGI.decode(t['local_ph'], 'pt-BR'))

# 3. The same, across scripts and language groups.
print()
for lang, text in [('en-US', 'hello world'),
                   ('ru', 'привет мир'),
                   ('hi', 'नमस्ते दुनिया'),
                   ('ko', '안녕하세요'),
                   ('th', 'ภาษา'),        # tonal; sentences are word-segmented, see 06
                   ('zh', '狂妄')]:        # tonal; sentences are word-segmented, see 06
    d = G.phonemize(text, lang).to_dict()
    t = LGI.to_local(d['gold_ph'], lang, d['gold_ph_count'])
    # tone/stress are one per phoneme; expand() lines them up with local_ph,
    # which is longer wherever a phoneme backed off to two tokens.
    assert len(LGI.expand(d['tone'], t['local_ph_count'])) == len(t['local_ph'])
    print('%-6s %-14s lang_group=%-16s local %d-way, gold %d-way'
          % (lang, text, t['lang_group'], t['n_local_ph'], t['n_gold_ph']))
    print('       phonemes %s' % d['phonemes'])
    print('       tone     %s' % d['tone'])
    print('       decoded  %s' % LGI.decode(t['local_ph'], lang))

    # Round trip: a gold phoneme on the language group's list decodes to itself,
    # anything else to <unk> -- and n_folded counts exactly those.
    keep = set(LGI.tokens(t['lang_group']))
    want = [p if p in keep else PI.UNK for p in PI.decode(d['gold_ph'])]
    assert LGI.decode(t['local_ph'], lang) == want
    if t['n_folded']:
        print('       %d phoneme(s) not on the %s list -> <unk>' % (t['n_folded'], t['lang_group']))

print()
print(G, dict(G.stats))
