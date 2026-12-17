"""Pins: pronunciations fixed by the user, looked up before anything else.

A pin says "this word, in this language, is always read this way". Like
eSpeak NG's `<lang>_extra` files, a pin file is a plain list the user edits;
the runtime looks a word up there first, then in the model file's lexicon, and
only then asks the network. Pins are never part of a model file and never used
in training.

File format (UTF-8, tab-separated, '#' starts a comment):

    # lang  word        ipa
    en      nvidia      ɛnˈvɪdiə
    en      GIF         ˈɡɪf          <- has capitals: matches "GIF" only, not "gif"
    en      route       ˈɹut
    en      route       ˈɹaʊt         <- a second line adds a variant; the first is used

- lang: a language of the model (BCP 47 code as the model uses it: en, pt-BR, fa).
- word: matched after the runtime's normalization (lowercase, NFC, letter
  folding) when written in lowercase; written with any capital it matches that
  exact spelling only (for acronyms such as US vs us).
- ipa: an IPA string with stress (ˈ ˌ), length (ː ˑ) and tone marks. It goes
  through the same label pipeline as every dictionary (decompose_ipa ->
  map_phoneme -> the group's local tokens), so a pin can only use sounds the
  group's inventory has; anything else is rejected with its line number.

    import zerzabar
    g = zerzabar.G2P(pins=['my_pins.tsv'])            # every language's pins, in one or more files
    g.pin('en', 'nvidia', 'ɛnˈvɪdiə')

    python -m zerzabar.pins MODEL.pt my_pins.tsv      # check a pin file against a model

The check prints each pin as the model's tokens and flags tokens the language's
dictionary never uses (English writes dark ɫ and tʃ as two tokens, for example):
the pin still works, but its notation differs from the dictionary words around it.
"""
import sys
import unicodedata

from . import text_normalization as TN


class PinError(ValueError):
    pass


def ipa_to_label(ipa, lang, lang_group):
    """IPA string -> (ph, stress, length, tone) on the group's local tokens.

    The same steps as training/preprocessing/prepare_dicts.label (the label
    pipeline every dictionary goes through). Raises PinError for a sound the
    group has no token for."""
    from . import lang_codes as LC
    from . import lang_group_inventory as LGI
    from . import phoneme_inventory_gold as PI
    from .ipa import TONE_INDEX, decompose_ipa, normalize_tone

    try:
        tag = LC.bcp47_to_tag(lang)
    except LC.UnsupportedLanguageError:       # a model language with no dictionary tag (ps)
        tag = lang
    if lang_group.startswith('fallback'):              # the fallback model writes gold tokens
        toks, table = PI.TOKENS, range(PI.N_TOKENS)
    else:
        rec = LGI.inventory(lang_group)
        toks, table = rec['tokens'], rec['gold_to_local']
    specials = set(PI.SPECIAL_TOKENS)
    d = decompose_ipa(unicodedata.normalize('NFC', ipa), lang=tag)
    ph, st, ln, tn = [], [], [], []
    for seg, s, l, t in zip(d['segments'], d['stress'], d['length'], d['tone']):
        mapped = PI.map_phoneme(seg)
        if mapped == [PI.UNK]:
            raise PinError(f'{seg!r} is not a known phoneme')
        ti = TONE_INDEX.get(normalize_tone(t), 0) if t else 0
        for m in mapped:
            loc = toks[table[PI.TOKEN_INDEX[m]]]
            if loc in specials:
                raise PinError(f'{seg!r} has no token in the {lang_group} group')
            ph.append(loc)
            st.append(s)
            ln.append(l)
            tn.append(ti)
    if not ph:
        raise PinError('empty pronunciation')
    return ph, st, ln, tn


class Pins:
    """lang -> word -> [output ids, ...] (first variant first), for one model's vocabulary."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.exact = {}      # (lang, word as written) for words with capitals
        self.norm = {}       # (lang, normalized word)

    def __len__(self):
        return sum(len(v) for v in self.exact.values()) + sum(len(v) for v in self.norm.values())

    def encode(self, lang, ipa):
        """IPA -> output ids for this model, or PinError."""
        if lang not in self.vocab.langs:
            raise PinError(f'{lang}: not a language of this model ({self.vocab.lang_group})')
        ph, st, ln, tn = ipa_to_label(ipa, lang, self.vocab.lang_group)
        missing = [p for p in ph if p not in self.vocab.out_index]
        if missing:
            raise PinError(f'tokens not in this model: {" ".join(missing)}')
        if any(t and t not in self.vocab.tone_id for t in tn):
            raise PinError('a tone this model does not have')
        return self.vocab.encode_target(ph, st, ln, tn)

    def add(self, lang, word, ipa, replace=False):
        """Pin `word` to `ipa`. A second pin of the same word adds a variant
        (after the first) unless replace=True."""
        ids = self.encode(lang, ipa)
        word = unicodedata.normalize('NFC', word.strip())
        if not word:
            raise PinError('empty word')
        if word != word.lower():
            table, key = self.exact, (lang, word)
        else:
            table, key = self.norm, (lang, TN.normalize_word(word, lang))
        if replace or key not in table:
            table[key] = [ids]
        elif ids not in table[key]:
            table[key].append(ids)

    def remove(self, lang, word):
        self.exact.pop((lang, word), None)
        self.norm.pop((lang, TN.normalize_word(word, lang)), None)

    def load(self, path, strict=True):
        """Read a pin file. strict: stop at the first bad line (PinError with
        file and line); else skip bad lines and return them as (line, error)."""
        bad = []
        for n, row in read_pin_file(path):
            try:
                if isinstance(row, PinError):
                    raise row
                self.add(*row)
            except PinError as e:
                if strict:
                    raise PinError(f'{path}:{n}: {e}') from None
                bad.append((n, str(e)))
        return bad

    def get(self, word, norm, lang):
        """Word as written and its normalized form -> [[ids], ...] or None."""
        return self.exact.get((lang, word)) or self.norm.get((lang, norm))


def read_pin_file(path):
    """A pin file -> (line number, (lang, word, ipa)) per pin; a malformed line gives
    (line number, PinError) instead."""
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            line = line.split('#', 1)[0].rstrip('\r\n')
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split('\t')]
            if len(parts) != 3 or not all(parts):
                yield n, PinError('expected 3 tab-separated columns: lang, word, ipa')
            else:
                yield n, tuple(parts)


def main():
    if len(sys.argv) < 3:
        sys.exit('usage: python -m zerzabar.pins MODEL.pt PINS.tsv [PINS.tsv ...]')
    from .group_model import GroupModel
    g2p = GroupModel.load(sys.argv[1])
    n_bad = 0
    for path in sys.argv[2:]:
        bad = g2p.pins.load(path, strict=False)
        for n, e in bad:
            print(f'{path}:{n}: {e}')
        n_bad += len(bad)
    used = {}      # lang -> tokens its lexicon uses (dictionary notation)

    def lex_tokens(lang):
        if lang not in used:
            t = set()
            lex = g2p.lexicon
            if lex and lex.size(lang):
                id_off, ids = lex._table(lang)['\0arrays']
                t = {g2p.vocab.out_tokens[i] for i in set(ids.tolist())}
            used[lang] = t
        return used[lang]

    for table in (g2p.pins.exact, g2p.pins.norm):
        for (lang, w), vs in sorted(table.items()):
            note = ''
            known = lex_tokens(lang)
            odd = sorted({p for v in vs for p in g2p.vocab.decode_target(v)[0]} - known) if known else []
            if odd:
                note = f'\t# not used by the {lang} dictionary: {" ".join(odd)}'
            print(f'{lang}\t{w}\t' + ' | '.join(g2p.vocab.to_ipa(v) for v in vs) + note)
    print(f'{len(g2p.pins)} pins, {n_bad} bad lines', file=sys.stderr)
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
