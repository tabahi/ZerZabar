"""One trained model file (one language group): words -> local tokens with stress, length and tone.

Most callers want zerzabar.G2P, which picks the model for each language and loads it
on first use. This class runs a single model file:

    from zerzabar.group_model import GroupModel
    m = GroupModel.load('tmp/checkpoints/abjad/v001_abjad_j.pt')          # CPU by default
    m.phonemize(['کتاب', 'دوست'], 'fa')
    # [{'word': 'کتاب', 'ph': ['k', 'e', 't', 'ɒ', 'b'], 'stress': [...], 'length': [...],
    #   'tone': [...], 'ipa': 'ketˈɒːb'}, ...]

    python -m zerzabar.group_model tmp/checkpoints/abjad/v001_abjad_j.pt fa کتاب دوست

A model file (<checkpoint_dir>/<name>.pt, written at the end of training) holds everything needed:
the network sizes, the weights and the vocabulary (vocab.json's contents). The
words are normalized as in training (zerzabar.text_normalization.normalize_word:
lowercase, NFC, Arabic letter variants); numbers must already be spelled out
(the runtime normalizer does that before the G2P).

A word is read by the first of: the user's pins (zerzabar/pins.py, pin files passed to
load or m.pins.add), the model file's lexicon (training/lexicon.py attaches one at
export), the runtime word rules (zerzabar/word_rules.py: ALL-CAPS acronyms, possessive
's, hyphenated compounds), and the network. Each result says which in 'source'.

    python -m zerzabar.group_model MODEL.pt en NHS two-year Biden's --pins my_pins.tsv
"""
import torch

from . import text_normalization as TN
from .g2p_model import PAD, G2PModel
from .lexicon import Lexicon
from .pins import Pins
from .vocab import Vocab
from .word_rules import WordRules, capitalized

FORMAT = 'zerzabar-model/1'
FORMATS = {FORMAT}


def half(state_dict):
    """Floating-point weights stored as float16 (half the file; no measured accuracy change,
    tmp/runs/prep/precision.md); other tensors as they are. Read back as float32 (load)."""
    return {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
            for k, v in state_dict.items()}


def save_bundle(path, model, vocab, extra=None):
    """Write a model file: format tag, network sizes, vocabulary, weights (stored float16)."""
    torch.save({'format': FORMAT, 'model_cfg': model.cfg, 'vocab': vocab.d,
                'state_dict': half(model.state_dict()), 'extra': extra or {}}, path)


class GroupModel:
    def __init__(self, model, vocab, device='cpu', lexicon=None, extra=None):
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.device = device
        self.lexicon = lexicon           # zerzabar.lexicon.Lexicon or None
        self.extra = extra or {}         # name, step, langs (a fine-tune's languages), ...
        self.pins = Pins(vocab)          # user pins (zerzabar/pins.py), empty until loaded
        self.rules = WordRules(vocab, self.pins.encode)

    @classmethod
    def load(cls, path, device='cpu', pins=()):
        """pins: pin files (zerzabar/pins.py) to load, looked up before everything else."""
        b = torch.load(path, map_location='cpu', weights_only=False)
        if b.get('format') not in FORMATS:
            raise ValueError(f'{path}: not a {FORMAT} file')
        model = G2PModel(**b['model_cfg'])
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in b['state_dict'].items()})
        lex = Lexicon(b['lexicon']) if b.get('lexicon') else None
        g = cls(model, Vocab(b['vocab']), device, lex, b.get('extra'))
        for p in ([pins] if isinstance(pins, str) else pins):
            g.pins.load(p)
        return g

    @property
    def langs(self):
        return self.vocab.langs

    def readable(self, word, lang):
        """True if the vocabulary has at least one character of the word."""
        return any(c in self.vocab.in_index for c in TN.normalize_word(word, lang))

    def encode(self, words, lang):
        """Normalized words -> padded input ids."""
        ids = [self.vocab.encode_word(w, lang) for w in words]
        S = max(len(x) for x in ids)
        src = torch.full((len(ids), S), PAD, dtype=torch.long)
        for i, x in enumerate(ids):
            src[i, :len(x)] = torch.tensor(x)
        return src.to(self.device)

    def _result(self, word, norm, ids, source, variants=None, parts=None):
        ph, st, ln, tn = self.vocab.decode_target(ids)
        r = {'word': word, 'norm': norm, 'ph': ph, 'stress': st, 'length': ln, 'tone': tn,
             'ipa': self.vocab.to_ipa(ids), 'ids': list(ids), 'source': source}
        if variants is not None:
            r['variants'] = [self.vocab.to_ipa(v) for v in variants]
        if parts is not None:
            r['parts'] = parts
        return r

    def _plan(self, word, lang, opts, depth=0):
        """One word -> a plan: {'source', 'ids' | 'net' | 'parts' (+ 'suffix')}.
        Order: pins, acronym, lexicon, possessive, compound, network."""
        norm = TN.normalize_word(word, lang)
        use_pins, use_lexicon, use_rules = opts
        lex = (lambda n: self.lexicon.get(n, lang)) if (use_lexicon and self.lexicon) else (lambda n: None)
        vs = self.pins.get(word, norm, lang) if use_pins else None
        if vs:
            return {'source': 'pin', 'norm': norm, 'ids': vs[0], 'variants': vs}
        if use_rules:
            ids = self.rules.acronym(
                word, lang, lambda w: bool(lex(TN.normalize_word(w, lang))
                                           or (use_pins and self.pins.get(w, TN.normalize_word(w, lang), lang))))
            if ids:
                return {'source': 'spelled', 'norm': norm, 'ids': ids}
        vs = lex(norm)
        if vs:
            ids = capitalized(lang, word, vs) if use_rules else vs[0]
            return {'source': 'lexicon', 'norm': norm, 'ids': ids, 'variants': vs}
        if use_rules and depth < 4:
            pos = self.rules.possessive(word, lang)
            if pos:
                base, suffix = pos
                return {'source': 'possessive', 'norm': norm, 'suffix': suffix,
                        'parts': [self._plan(base, lang, opts, depth + 1)]}
            parts = self.rules.compound(word)
            if parts:
                plans = [self._plan(p, lang, opts, depth + 1) for p in parts]
                if any(p['source'] != 'model' for p in plans):     # else the network reads it whole
                    return {'source': 'compound', 'norm': norm, 'parts': plans}
        return {'source': 'model', 'norm': norm, 'net': norm}

    def _net_words(self, plan, out):
        if 'net' in plan:
            out.add(plan['net'])
        for p in plan.get('parts', ()):
            self._net_words(p, out)

    def _resolve(self, plan, net, lang):
        """Plan + network outputs -> (ids, [source of each part])."""
        if 'ids' in plan:
            return plan['ids'], plan['source']
        if 'net' in plan:
            return net[plan['net']], 'model'
        got = [self._resolve(p, net, lang) for p in plan['parts']]
        ids = [i for g in got for i in g[0]]
        if plan.get('suffix'):
            ids = ids + self.rules.possessive_suffix(lang, ids)
        return ids, [g[1] for g in got]

    @torch.no_grad()
    def _network(self, words, lang, decoder, batch_size):
        out = {}
        for k in range(0, len(words), batch_size):
            chunk = words[k:k + batch_size]
            src = self.encode(chunk, lang)
            if decoder == 'ar':
                seqs = self.model.greedy_decode(src, self.vocab.bos, self.vocab.eos)
            else:
                seqs = self.model.ctc_decode(src)
            for w, seq in zip(chunk, seqs):
                ids = [int(x) for x in seq]
                if self.vocab.eos in ids:
                    ids = ids[:ids.index(self.vocab.eos)]
                out[w] = [x for x in ids if x not in (PAD, self.vocab.bos)]
        return out

    def phonemize(self, words, lang, decoder='ar', batch_size=256, use_lexicon=True,
                  use_pins=True, use_rules=True):
        """words (one language, as written: case matters for pins and acronyms) ->
        one dict per word, in order.

        Each word is read by the first of these that knows it ('source'):
          pin         the user's pins (zerzabar/pins.py)
          spelled     an ALL-CAPS acronym read letter by letter (zerzabar/word_rules.py)
          lexicon     the model file's dictionary (first variant; all in 'variants')
          possessive  word's / words': the word read on its own, plus the s sound
          compound    a hyphenated word: each part read on its own and joined
          model       the network: decoder 'ar' (autoregressive, the main one) or 'ctc'
        possessive and compound results list their parts' sources in 'parts'."""
        if lang not in self.vocab.langs:
            raise ValueError(f'{lang}: not in this model ({self.vocab.lang_group}: {self.vocab.langs})')
        if decoder not in ('ar', 'ctc'):
            raise ValueError(decoder)
        opts = (use_pins, use_lexicon, use_rules)
        plans = [self._plan(w, lang, opts) for w in words]
        need = set()
        for p in plans:
            self._net_words(p, need)
        net = self._network(sorted(need), lang, decoder, batch_size) if need else {}
        out = []
        for w, p in zip(words, plans):
            ids, parts = self._resolve(p, net, lang)
            out.append(self._result(w, p['norm'], ids, p['source'], p.get('variants'),
                                    parts if 'parts' in p else None))
        return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description='words -> local tokens (pins, lexicon, rules, network)')
    ap.add_argument('model')
    ap.add_argument('lang')
    ap.add_argument('words', nargs='+')
    ap.add_argument('--pins', action='append', default=[], help='pin file (repeatable)')
    a = ap.parse_args()
    g2p = GroupModel.load(a.model, pins=a.pins)
    for r in g2p.phonemize(a.words, a.lang):
        print(f'{r["word"]}\t{r["ipa"]}\t{" ".join(r["ph"])}\t{r["source"]}')


if __name__ == '__main__':
    main()
