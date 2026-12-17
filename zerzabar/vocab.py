"""Vocabulary of a language group's G2P model: words -> input ids, output ids -> labels.

Loaded from a vocab.json dict (written by training/data/vocab.py, also stored in
every exported model). Pure Python, no torch: the tables are all an ONNX runtime
needs too.

Input (encoder):  <lang:xx> <src:dict|espeak> c1 c2 ... cn
    ids: <pad> <unk> | <src:dict> <src:espeak> | <lang:..> per language | chars
    The source tag is a plain token naming where a training row's labels come
    from. At inference a language uses its fixed `infer_source`.

Output (decoder): <bos> [ˈ|ˌ] token [ː|ˑ] [tone] ... <eos>
    ids: <pad> <bos> <eos> | ˈ ˌ ː ˑ | local tokens (inventory order) | tones
    A stress mark comes before its token, a length mark and a tone after it.
    Id 0 (<pad>) doubles as the CTC blank: it is never a target.
"""
import json
import unicodedata

IN_SPECIALS = ['<pad>', '<unk>']
SOURCES = ['dict', 'espeak']
OUT_SPECIALS = ['<pad>', '<bos>', '<eos>']
STRESS = {1: 'ˈ', 2: 'ˌ'}
LENGTH = {2: 'ː', 1: 'ˑ'}
NOT_OUTPUT = {'<blank>', 'SIL', 'noise', '<unk>'}
CHAO = {'5': '˥', '4': '˦', '3': '˧', '2': '˨', '1': '˩'}
PAD = 0          # also the CTC blank


def chao(tone):
    return ''.join(CHAO[c] for c in tone)


class Vocab:
    """Encode words and targets to ids and back, from a vocab.json dict."""

    def __init__(self, d):
        self.d = d
        self.lang_group = d['lang_group']
        self.in_tokens = d['input']
        self.out_tokens = d['output']
        self.in_index = {t: i for i, t in enumerate(self.in_tokens)}
        self.out_index = {t: i for i, t in enumerate(self.out_tokens)}
        self.unk = self.in_index['<unk>']
        self.bos = self.out_index['<bos>']
        self.eos = self.out_index['<eos>']
        self.langs = d['langs']
        self.infer_source = d['infer_source']
        self.tone_vocab = d['tone_vocab']
        self.tone_token = {i: chao(t) for i, t in enumerate(self.tone_vocab) if t}
        self.token_tone = {v: k for k, v in self.tone_token.items()}
        self.stress_id = {k: self.out_index[v] for k, v in STRESS.items()}
        self.length_id = {k: self.out_index[v] for k, v in LENGTH.items()}
        self.marker_stress = {v: k for k, v in self.stress_id.items()}
        self.marker_length = {v: k for k, v in self.length_id.items()}
        self.tone_id = {k: self.out_index[v] for k, v in self.tone_token.items()
                        if v in self.out_index}
        self.marker_tone = {v: k for k, v in self.tone_id.items()}

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))

    @property
    def n_in(self):
        return len(self.in_tokens)

    @property
    def n_out(self):
        return len(self.out_tokens)

    def encode_word(self, word, lang, source=None):
        """word -> input ids: [<lang:..>, <src:..>, chars...]. Unknown chars -> <unk>."""
        source = source or self.infer_source[lang]
        word = unicodedata.normalize('NFC', word)
        return ([self.in_index[f'<lang:{lang}>'], self.in_index[f'<src:{source}>']]
                + [self.in_index.get(c, self.unk) for c in word])

    def encode_target(self, ph, stress, length, tone):
        """Token and layer lists (as in the preprocessed TSV) -> output ids, no <bos>/<eos>."""
        out = []
        for p, s, l, t in zip(ph, stress, length, tone):
            if s:
                out.append(self.stress_id[s])
            out.append(self.out_index[p])
            if l:
                out.append(self.length_id[l])
            if t:
                out.append(self.tone_id[t])
        return out

    def decode_target(self, ids):
        """Output ids -> (ph, stress, length, tone). Stops at <eos>; a marker with
        no token to attach to is dropped, a repeated one keeps the last."""
        ph, st, ln, tn = [], [], [], []
        pending = 0
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i in (PAD, self.bos):
                continue
            if i in self.marker_stress:
                pending = self.marker_stress[i]
            elif i in self.marker_length:
                if ph:
                    ln[-1] = self.marker_length[i]
            elif i in self.marker_tone:
                if ph:
                    tn[-1] = self.marker_tone[i]
            else:
                ph.append(self.out_tokens[i])
                st.append(pending)
                ln.append(0)
                tn.append(0)
                pending = 0
        return ph, st, ln, tn

    def to_ipa(self, ids):
        """Output ids -> IPA string (the same rendering as prepare_dicts.render_ipa)."""
        ph, st, ln, tn = self.decode_target(ids)
        return render_ipa(ph, st, ln, [self.tone_token.get(t, '') for t in tn])


def render_ipa(ph, st, ln, tones):
    """Tokens with stress, length and tone letters (one string per token, '' for
    none) -> an IPA string that ipa.decompose_ipa reads back to the same layers.

    A tone letter closes its syllable, and decompose_ipa gives it to the syllable's
    nucleus wherever it stands, so it is written after the syllable's end:
      - after the following consonants when only untoned consonants are left in
        the word (faːn˨, kʰrap̚˦˥);
      - after a following coda p/t/k (lɐp˨jɐu): written before it, the stop would
        re-read as the next syllable's onset (Chinese onsets are b d ɡ);
      - else right after its token."""
    from .ipa import is_vowel
    n = len(ph)
    after = [[] for _ in range(n)]
    for i, t in enumerate(tones):
        if not t:
            continue
        if i + 1 < n and all(not is_vowel(ph[k]) and not tones[k] for k in range(i + 1, n)):
            j = n - 1
        elif _coda_stop(ph, i + 1):
            j = i + 1
        else:
            j = i
        after[j].append(t)
    return ''.join(STRESS.get(s, '') + p + LENGTH.get(l, '') + ''.join(after[i])
                   for i, (p, s, l) in enumerate(zip(ph, st, ln)))


CODA_STOPS = frozenset({'p', 't', 'k'})


def _coda_stop(ph, j):
    """ph[j] is an unaspirated p/t/k that is not the first half of an aspirated
    affricate (t sʰ, t ɕʰ: an onset)."""
    return (j < len(ph) and ph[j] in CODA_STOPS
            and not (j + 1 < len(ph) and ph[j + 1].endswith('ʰ') and ph[j + 1] not in ('pʰ', 'tʰ', 'kʰ')))


