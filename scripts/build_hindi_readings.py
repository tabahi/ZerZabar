"""The readings of Urdu words, from Hindi text: Devanagari writes the vowels that Urdu leaves out (खिलें, खुलें are both کھلیں).

    python scripts/build_hindi_readings.py        # -> tmp/heteronyms/hindi/readings.json, about a minute, no GPU

A Hindi word is rewritten in Urdu letters, with the vowel of each letter kept aside as its key, and matched to the words of Urdu
text by classes of letters that sound alike. The key has one mark per letter: i u (zer, pesh), '.' (zabar or nothing: neither
script tells them apart), and for و and ی which vowel they are (U O W, I E Y) or C, a consonant.
The IPA of a reading is the one ZerZabar gives the word today, with only the vowels that differ changed.
"""
import glob
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
LEIPZIG = os.path.join(ROOT, 'tmp', 'leipzig')
OUT = os.path.join(ROOT, 'tmp', 'heteronyms', 'hindi', 'readings.json')
DEVA = re.compile('[\u0900-\u0963]+')
URDU = re.compile('[\u0621-\u064a\u0670-\u06d3]+')

NUKTA = '\u093c'
CONS = dict(zip('कगचजटडतदनणञङपबमयरलळवशषसह', 'ک گ چ ج ٹ ڈ ت د ن ن ن ن پ ب م ی ر ل ل و ش ش س ہ'.split()))
CONS.update(zip('खघछझठढथधफभ', 'کھ گھ چھ جھ ٹھ ڈھ تھ دھ پھ بھ'.split()))
DOTTED = {'क': 'ق', 'ख': 'خ', 'ग': 'غ', 'ज': 'ز', 'झ': 'ز', 'फ': 'ف', 'ड': 'ڑ', 'ढ': 'ڑھ'}
LOOSE = 'कखगजफ'                                     # most Hindi text leaves their dot out
LONG = {'ा': ('ا', '.'), 'ॉ': ('ا', '.'), 'ी': ('ی', 'I'), 'े': ('ی', 'E'), 'ै': ('ی', 'Y'),
        'ू': ('و', 'U'), 'ो': ('و', 'O'), 'ौ': ('و', 'W')}
ALONE = {'आ': 'ा', 'ऑ': 'ॉ', 'ई': 'ी', 'ए': 'े', 'ऐ': 'ै', 'ऊ': 'ू', 'ओ': 'ो', 'औ': 'ौ'}
SHORT = {'ि': 'i', 'ु': 'u'}
SAME = str.maketrans({'ص': 'س', 'ث': 'س', 'ذ': 'ز', 'ض': 'ز', 'ظ': 'ز', 'ژ': 'ز', 'ط': 'ت', 'ح': 'ہ', 'ة': 'ہ', 'ۃ': 'ہ', 'أ': 'ا'})
ENDINGS = 'نا نے نی تا تے تی تیں ا ے ی یں و وں ں یا ئے ئی ئیں کر یے یے'.split()


def fold(word):
    """An Urdu word -> (its letters by classes of sound, the index in the word of each). ئ is kept: Hindi has a vowel after a
    vowel there. A ع inside the word is kept too, so that it matches nothing: Hindi does not show it."""
    out, at = '', []
    for i, c in enumerate(word):
        c = c.translate(SAME)
        if c == 'ء' and i == len(word) - 1:
            continue
        if i == 0 and c == 'ع':
            c = 'ا'
        elif i == 1 and c == 'ا' and word[0] == 'ع':
            out, at = 'آ', [1]
            continue
        elif c == 'آ' and i:
            c = 'ا'
        elif c == 'ہ' and i and i == len(word) - 1 and word[i - 1] not in 'اویے':
            c = 'ا'
        if c == 'ؤ':
            out, at = out + 'ئ', at + [i]
            c = 'و'
        out, at = out + c, at + [i]
    return out, at


def parse(word, loose=(), hiatus=0):
    """A Hindi word -> (its letters as fold() gives them, the key), or None. `loose`: the letters read as if dotted.
    `hiatus` 1: किए is کئے, not کیے."""
    w = unicodedata.normalize('NFD', word).replace('ँ', 'ं').replace('\u200d', '')
    out, key, i, n = [], [], 0, len(w)

    def add(letters, marks):
        out.extend(letters)
        key.extend(marks)
    while i < n:
        c = w[i]
        i += 1
        if c in CONS:
            dot = i < n and w[i] == NUKTA
            i += dot
            s = DOTTED[c] if (dot or c in loose) and c in DOTTED else CONS[c]
            if out and i > 1 and w[i - 2 - dot] == '्' and s[0] == ''.join(out)[-1:] and len(s) == 1 and s not in 'یو':
                key[-1] = '.'                       # doubled: one Urdu letter
            elif len(out) and len(s) == 2 and w[i - 2 - dot] == '्' and s[0] == out[-1]:
                add(s[1], '.')                      # च्छ
            else:
                add(s, 'C' if s in 'یو' else '.' * len(s))
        elif c in SHORT:
            if not out:
                return None
            if out[-1] in 'یو' and key[-1] == 'C':
                key[-1] = {'i': 'j', 'u': 'v'}[SHORT[c]]
            else:
                key[-1] = SHORT[c]
        elif c in LONG:
            add(*LONG[c])
        elif c in 'अइउ':
            if out:
                return None
            add('ا', {'अ': '.', 'इ': 'i', 'उ': 'u'}[c])
        elif c in ALONE:
            letter, mark = LONG[ALONE[c]]
            if not out:
                add('آ' if letter == 'ا' else 'ا' + letter, '.' if letter == 'ا' else '.' + mark)
            else:
                if key[-1] == 'i' and not hiatus:   # लिए is لیے
                    key[-1] = '.'
                    add('ی', 'I')
                else:
                    if key[-1] == 'u':              # हुआ is ہوا, हुए is ہوئے
                        key[-1] = '.'
                        add('و', 'U')
                    if letter != 'ا':
                        add('ئ', '.')
                add(letter, mark)
        elif c == 'ृ':
            if out:
                key[-1] = 'i'
            add('ر', '.')
        elif c == 'ं':
            add('ں' if i == n else 'ن', '.')
        elif c in '्' + NUKTA:
            pass
        else:
            return None
    if key and key[-1] in 'iujv':                   # बिंदु: such endings are not in Urdu
        return None
    # دیا: iy before a vowel is written and read like ī
    for k in range(len(key) - 1):
        if key[k] == 'i' and out[k + 1] == 'ی' and key[k + 1] == 'C':
            key[k], key[k + 1] = '.', 'I'
    if len(out) > 1 and out[-1] == 'ی' and key[-1] in 'EY':
        out[-1] = 'ے'
    return (''.join(out), ''.join(key)) if out else None


VOWELS = {'i': 'ɪ', 'u': 'ʊ', 'I': 'i', 'E': 'e', 'Y': 'ɛ', 'U': 'u', 'O': 'o', 'W': 'ɔ'}
OF_IPA = {'ɪ': 'i', 'ʊ': 'u', 'i': 'I', 'ĩ': 'I', 'e': 'E', 'ẽ': 'E', 'ɛ': 'Y', 'u': 'U', 'ũ': 'U', 'o': 'O', 'õ': 'O', 'ɔ': 'W'}
NASAL = {'ĩ': 'i', 'ẽ': 'e', 'ũ': 'u', 'õ': 'o', 'ã': 'a'}


def letters_of(aligner, word, ph, length):
    """The sounds of each letter; a short vowel before a letter's consonant (n: ʊ n) goes to the letter before, which carries it."""
    al = aligner.align(word, ph)
    if al:
        al = [list(a) for a in al]
        for i in range(1, len(al)):
            while len(al[i]) > 1 and (ph[al[i][0]] in 'ɪʊʌəɛ' or ph[al[i][0]] == 'a') and not length[al[i][0]] and ph[al[i][1]] not in OF_IPA and word[i] not in 'اآع' and al[i] != al[i - 1]:
                al[i - 1].append(al[i].pop(0))
    return al


def stem(word, counts):
    """A verb form -> (its stem, its ending, how many letters of fold(word) the stem has), else (None, '', 0)."""
    for e in sorted({*ENDINGS, ''}, key=len, reverse=True):
        s = word[:len(word) - len(e)]
        if len(s) > 1 and word.endswith(e) and all(counts[s + x] >= 5 for x in ('نا', 'نے', 'تا', 'تے')):
            return s, e, len(fold(s + 'ب')[0]) - 1
    return None, '', 0


def ipa_key(word, ph, align):
    """The key of a reading (phonemes, sounds of each letter) in the letters of fold(word)."""
    letters, at = fold(word)
    key = []
    for c, i in zip(letters, at):
        sounds = [ph[j] for j in align[i]]
        if c in 'یوے':
            k = next((OF_IPA[s] for s in sounds if OF_IPA.get(s, 'i') in 'IEYUOW'), 'C')
            key.append(k)
        else:
            key.append(next((OF_IPA[s] for s in sounds if s in 'ɪʊ'), '.'))
    for k in range(len(key) - 1):                   # as in parse(): ʊ before و and ɪ before ی, then a vowel
        for short, letter, long in (('i', 'ی', 'I'), ('u', 'و', 'U')):
            if key[k] == short and letters[k + 1] == letter and key[k + 1] == 'C':
                key[k], key[k + 1] = '.', long
    return ''.join(key)


def similar(a, b):
    """Whether two keys differ in a way the ear knows: '.' against C on و ی is only a doubt of the letters."""
    return all(x == y or {x, y} <= set('Cjv.') for x, y in zip(a, b))


def rewrite(word, reading, align, old, new):
    """The layers (ph, stress, length, tone) of `reading` with the vowels of key `old` changed to those of `new`, or None."""
    letters, at = fold(word)
    ph, st, ln, tn = map(list, reading)
    edits = []
    for c, i, a, b in zip(letters, at, old, new):
        if a == b or {a, b} <= set('Cjv.'):
            continue
        js = align[i]
        if c in 'یوے':
            if a not in 'IEYUOW' or b not in 'IEYUOW':
                return None
            j = next((j for j in js if OF_IPA.get(ph[j]) == a), None)
            if j is None:
                return None
            v = VOWELS[b]
            edits.append(('set', j, unicodedata.normalize('NFC', v + '\u0303') if ph[j] in NASAL else v))
            if edits[-1][2] in ('ɛ̃', 'ɔ̃'):
                return None
        else:
            j = next((j for j in js if ph[j] in 'ɪʊʌəɛ' or ph[j] == 'a' and not ln[j] and (c != 'ا' or i == 0)), None)
            if j is not None:
                edits.append(('set', j, VOWELS.get(b) or ('ʌ' if st[j] == 1 else 'ə')))
            elif b in 'iu':
                if not js or len(js) > 1 or ph[js[0]] == 'a':
                    return None
                edits.append(('add', js[-1] + 1, VOWELS[b]))
            else:
                return None
    for kind, j, v in sorted(edits, key=lambda e: -e[1]):
        if kind == 'set':
            ph[j] = v
        else:
            for layer, x in ((ph, v), (st, 0), (ln, 0), (tn, 0)):
                layer.insert(j, x)
    return ph, st, ln, tn


VARIANTS = {frozenset('EY'), frozenset('OW'), frozenset('OU'), frozenset('C.')}


def lines(pattern):
    return [l.rstrip('\n').split('\t')[-1] for f in sorted(glob.glob(os.path.join(LEIPZIG, pattern, '*sentences.txt'))) for l in open(f, encoding='utf-8')]


class Matcher:
    """Hindi word -> the Urdu word it is, among those of Urdu text, and its key. `now`: Urdu word -> the key of its present reading."""

    def __init__(self, counts, now):
        self.by, self.now = defaultdict(list), now
        for w, n in counts.most_common():
            if n >= 5 and len(w) > 1 and w in now:
                self.by[fold(w)[0]].append((n, w))
        self.match = lru_cache(None)(self._match)

    def _match(self, hindi):
        found = {}
        d = unicodedata.normalize('NFD', hindi)
        bare = [c for c in LOOSE if re.search(c + '(?!' + NUKTA + ')', d)]
        for hiatus in (0, 1):
            for pick in product((0, 1), repeat=len(bare)):
                p = parse(hindi, [c for c, x in zip(bare, pick) if x], hiatus)
                for n, w in self.by.get(p[0], ())[:3] if p else ():
                    # काबिल is قابل, काबुल کابل: a word that is read so today comes first, then the spelling, then the usual word
                    score = (similar(self.now[w], p[1]), n * (1 if not any(pick) else .1))
                    found[w] = max(found.get(w, (score, p[1])), (score, p[1]))
        if not found:
            return None
        w = max(found, key=lambda w: found[w][0])
        return w, found[w][1]


def present(urdu):
    """Urdu word -> the reading ZerZabar gives it without the heteronym table: (ipa, source, ph, stress, length, tone)."""
    import pickle
    import zerzabar
    path = os.path.join(os.path.dirname(OUT), 'present.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    g = zerzabar.G2P(device='cuda', heteronyms_warn=False)
    words = [w for w, n in urdu.items() if n >= 5]
    out = {}
    for k in range(0, len(words), 4000):
        out.update(zip(words[k:k + 4000], g._readings(words[k:k + 4000], 'ur', (True, False, False))))
    pickle.dump(out, open(path, 'wb'))
    return out


def main():
    import zerzabar
    from zerzabar.align import Aligner
    from zerzabar.text_normalization import normalize_word
    hindi, urdu = Counter(), Counter()
    for l in lines('hin_*'):
        hindi.update(DEVA.findall(l))
    for l in lines('urd*'):
        urdu.update(normalize_word(w, 'ur') for w in URDU.findall(l))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    aligner, now, keys_now, cuts, why = Aligner.load('ur'), present(urdu), {}, {}, Counter()
    for w, r in now.items():
        al = letters_of(aligner, w, r[2], r[4]) if r and r[2] and len(w) < 16 and r[1] not in ('spelled', 'number') else None
        if al:
            cuts[w], keys_now[w] = al, ipa_key(w, r[2], al)
    m, found = Matcher(urdu, keys_now), defaultdict(lambda: defaultdict(Counter))
    for h, n in hindi.items():
        got = m.match(h) if len(h) > 1 else None
        if got:
            found[got[0]][got[1]][h] += n
    with open(os.path.join(os.path.dirname(OUT), 'match.json'), 'w', encoding='utf-8') as f:      # the whole mapping, to write sentences with
        json.dump([[h, *m.match(h)] for h in hindi if len(h) > 1 and m.match(h)], f, ensure_ascii=False)
    # doubled letters are left out of the key: खिल्ली is no form of खिलना. Spellings that a far more usual one of the key covers go
    for keys in found.values():
        for key, hs in keys.items():
            most = max(hs.values())
            for h in [h for h, n in hs.items() if n < .1 * most]:
                del hs[h]
    # verbs: the readings of a stem, from all its forms together
    stems = defaultdict(lambda: defaultdict(Counter))
    for w, keys in found.items():
        s, e, k = stem(w, urdu)
        if s:
            for key, hs in keys.items():
                stems[s][e][key[:k]] += sum(hs.values())
    heads = {}
    for s, forms in stems.items():                  # those that several forms have
        fam = Counter()
        for c in forms.values():
            fam.update(c)
        total = sum(fam.values())
        heads[s] = {h: c for h, c in fam.items() if c >= .03 * total and c >= 5 and sum(x[h] >= 2 for x in forms.values()) >= min(3, len(forms))}
    g = zerzabar.G2P(device='cpu', heteronyms_warn=False)
    model = g.model('ur')
    out = {}
    for w in found:
        r, al, old = now[w], cuts[w], keys_now[w]
        own = Counter({k: sum(h.values()) for k, h in found[w].items()})
        spelled = {k: [x for x, _ in h.most_common(4)] for k, h in found[w].items()}
        s, e, k = stem(w, urdu)
        if s and len(heads[s]) > 1:                 # the family's readings that this form can have, with a small weight
            total, tails = sum(heads[s].values()), Counter()
            for key, c in own.items():
                tails[key[k:]] += c
            for head, c in heads[s].items():
                for tail, t in tails.items():
                    own[head + tail] += 10 * c / total * t / sum(tails.values())
                    spelled.setdefault(head + tail, [])
            for key in [key for key in own if key[:k] not in heads[s]]:
                del own[key]                        # खली among खुली, खिली
        merged = []                                 # [key, count]
        for key, c in own.most_common():
            same = next((x for x in merged if similar(x[0], key)), None)
            if same:
                same[1] += c
                spelled[same[0]] = spelled[same[0]] + [x for x in spelled[key] if x not in spelled[same[0]]]
            else:
                merged.append([key, c])
        total = sum(c for _, c in merged)
        rows = []
        for key, c in merged:
            if c < 3 and not (c >= .1 and s and key[:k] in heads[s] and len(heads[s]) > 1) or c < .02 * total:
                continue
            top = merged[0][0]
            if c < .1 * total and {frozenset(x) for x in zip(key, top) if x[0] != x[1]} <= VARIANTS:
                continue                            # टैस्ट, टेस्ट: one word, two spellings
            if similar(key, old):
                ipa = r[0]
            else:
                new = rewrite(w, r[2:], al, old, key)
                if new is None:
                    why['cannot rewrite'] += 1
                    continue
                try:
                    ipa = model.vocab.to_ipa(model.vocab.encode_target(*new))
                    model.pins.encode('ur', ipa)
                except Exception as e:
                    why[type(e).__name__] += 1
                    continue
            rows.append({'key': key, 'n': round(c, 1), 'ipa': ipa, 'hindi': spelled[key], 'now': similar(key, old)})
        if rows:
            out[w] = {'count': urdu[w], 'ipa': r[0], 'key': old, 'source': r[1], 'readings': rows}
            if s:
                out[w].update(stem=s, head=k, shares=heads[s])
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
    tot = sum(urdu.values())
    many = [w for w in out if len(out[w]['readings']) > 1]
    print(f'{len(out)} words, {sum(urdu[w] for w in out) / tot:.1%} of tokens; {len(many)} with 2+ readings, {sum(urdu[w] for w in many) / tot:.1%}; lost {dict(why)}')


if __name__ == '__main__':
    main()
