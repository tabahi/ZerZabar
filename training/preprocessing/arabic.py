"""Arabic (ar, abjad group): its dictionary split, and the private training dictionary in the dictionary's notation.

    python training/preprocessing/arabic.py     # -> data/train/ara.tsv, data/test/ara.tsv

The dictionary of ar, and so its test words and its lookup table, is WikiPron (sources/wikipron/ara_arab_broad.tsv,
CC BY-SA 4.0). The split written here has the test words the fallback model was tested on while it read Arabic
(prepare_fallback's hash), so the two models can be compared on the same words. prepare_dicts carves valid out of train.

The private dictionary (tmp/private/, prepare_dicts.EXTRA_SOURCES) is trained on and never shipped in a lookup table.
`private_ipa` rewrites its transcriptions to WikiPron's conventions. Of the 3,673 words the two share, 74% have a
reading in common as they are and 91% after the rewrite. The rewritten dictionary is saved as PRIVATE and reused;
it is made from PRIVATE_RAW when the file is missing, so delete it after changing the rules or the raw file.
"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

PRIVATE_RAW = 'tmp/private/arabic_private_dict_new.txt'
PRIVATE = 'tmp/private/arabic_private_dict_new.wikipron.txt'

SUN = ('tˤ', 'dˤ', 'sˤ', 'ðˤ', 't', 'θ', 'd', 'ð', 'r', 'z', 's', 'ʃ', 'l', 'n')
_AL = re.compile('^[وف]?[بك]?ال')              # (wa/fa) (bi/ka) + the article
_LIL = re.compile('^[وف]?لل')                   # (wa/fa) li/la + the article, written without its alif


def private_variants(field):
    """'/a/, /b/' -> ['a', 'b']"""
    return re.findall(r'/([^/]*)/', field)


def private_ipa(word, ipa):
    """One transcription of the private dictionary -> the same reading as WikiPron writes it."""
    s = ipa.replace('dʒʒ', 'd͡ʒd͡ʒ').replace('dʒ', 'd͡ʒ')          # ج is one affricate
    s = s.replace('eɪ', 'aj').replace('aʊ', 'aw')                  # diphthongs end in a glide
    s = re.sub('iː(?=[aiu])', 'ij', s)                             # a long vowel before a vowel: زياد zijaːd
    s = re.sub('uː(?=[aiu])', 'uw', s)
    if word.startswith('آ') and s.startswith('aː'):                # آ is ʔaː
        return 'ʔ' + s
    if _AL.match(word):
        m = re.match('^((?:wa|fa)?(?:bi|ka)?)aːl', s)              # aːl -> al, wal, bil, kal, fabil, ...
        pre = (m.group(1) or 'a') if m else None
    elif _LIL.match(word):
        m = re.match('^((?:wa|fa)?l[ia])l', s)
        pre = m.group(1) if m else None
    else:
        return s
    if not m:
        return s
    rest = s[m.end():]
    c = next((c for c in SUN if rest.startswith(c)), 'l')          # sun letters assimilate the l: addaːnuːb
    return pre + c + rest


def private_dict():
    """Path of the rewritten private dictionary (same format as the raw one), written first if it is not there."""
    from training.preprocessing.prepare_dicts import normalize_word
    out = os.path.join(REPO, PRIVATE)
    if not os.path.exists(out):
        with open(os.path.join(REPO, PRIVATE_RAW), encoding='utf-8') as f, \
                open(out + '.tmp', 'w', encoding='utf-8') as g:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) != 2:
                    continue
                word = normalize_word(parts[0].strip(), 'ara')
                vs = [private_ipa(word, v) for v in private_variants(parts[1])]
                if vs:
                    g.write(parts[0] + '\t' + ', '.join(f'/{v}/' for v in vs) + '\n')
        os.replace(out + '.tmp', out)
        print('wrote', out)
    return out


def main():
    from training.preprocessing.prepare_dicts import normalize_word
    from training.preprocessing.prepare_fallback import h, read_wikipron
    path = os.path.join(REPO, 'sources', 'wikipron', 'ara_arab_broad.tsv')
    usable, _, _ = read_wikipron(path, 'ar')
    share = min(0.1, 300 / len(usable))
    test = {w for w in usable if share <= h('ar', w) < 2 * share}
    raw = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) != 2:
                continue
            vs = raw.setdefault(normalize_word(parts[0].strip(), 'ara'), [])
            vs += [v for v in (x.strip() for x in parts[1].split('~')) if v not in vs]
    for split, keep in (('train', lambda w: w not in test), ('test', lambda w: w in test)):
        out = os.path.join(REPO, 'data', split, 'ara.tsv')
        words = sorted(w for w in raw if keep(w))
        with open(out, 'w', encoding='utf-8') as f:
            f.writelines(f'{w}\t{",".join(raw[w])}\n' for w in words)
        print(f'wrote {out}: {len(words):,} words')


if __name__ == '__main__':
    main()
