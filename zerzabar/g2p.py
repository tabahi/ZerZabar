"""zerzabar.G2P: text or words in any supported language -> phonemes with stress, length and tone.

    import zerzabar
    g = zerzabar.G2P()                                   # models from $ZERZABAR_MODELS (see models.py)
    r = g.phonemize('The NHS said no.', 'en')
    r.ipa          # ['ðə', 'ˈɛnˈeɪtʃˈɛs', 'sˈɛd', 'nˈoʊ']
    r.source       # ['lexicon', 'spelled', 'lexicon', 'lexicon']
    r.phonemes     # ['ð', 'ə', 'ɛ', 'n', ...]     one entry per phoneme, with
    r.stress, r.length, r.tone, r.word_num        # the same length
    r.to_dict()    # plain dict, for JSON

One instance serves every language: the model of a language is loaded the first
time it is asked for (models.Registry picks it). Options are per call, never
instance state, so one instance can be shared by callers that want different
settings:

    dictionary   look words up in the model file's lexicon first (default True)
    rules        acronyms, possessive 's, hyphenated compounds (default True)
    pins         the user's pins (default True)

A word is read by the first of: a pin, an acronym spelled out, the lexicon, the
possessive and compound rules, the network (group_model.GroupModel.phonemize).
In a list of words, a one-letter Slavic preposition then takes the voicing of the
next word (word_rules.clitic; source 'context'). A heteronym (record, live, object) takes
its usual reading, or with heteronyms_auto the one a language model picks for the sentence
(heteronyms.py; source 'context'); `rules` governs both. In text, word^2 picks a reading (G2P.variants lists them) and [[ipa]]
is read as written; both beat the pins, the dictionary and the context. b!ook, sea~ and
ma=214 then set the stress, length and tone of a word's reading (marks.py).
A word with digits is read out first (text_normalization.verbalize: '1984' ->
nineteen eighty-four, one word with the IPA of each spoken word joined by
spaces; source 'number'). Results are cached per (language, word, options).

A language no group model has is read by the fallback model (models.py), if there is
one: with its own tag if it was trained on (Arabic, Romanian, ...), else as 'und', a
guess from the spelling alone; Result.approximate is then True. fallback=False turns
the 'und' readings off: such a language raises UnsupportedLanguageError.
"""
import re
import warnings
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field

from . import lang_codes as LC
from . import marks as MK
from . import phoneme_features as PF
from . import phoneme_inventory_gold as PI
from . import text_normalization as TN
from . import word_segmentation as WS
from .align import Aligner
from .group_model import GroupModel
from .heteronyms import Heteronyms, LanguageModel, resolve_device
from .ipa import N_LENGTHS, N_STRESS, N_TONES, TONE_VOCAB
from .models import Registry
from .pins import PinError, read_pin_file
from .word_rules import CLITICS, clitic

UnsupportedLanguageError = LC.UnsupportedLanguageError

_PICK = re.compile(r'\^(\d+)(?!\w)')                  # read^2: the word's second reading
_INLINE = re.compile(r'\[\[(.*?)\]\]', re.S)            # [[ˈɹɛd]]: an exact pronunciation
_MARKUP = re.compile(r'(\[\[.*?\]\]|(?<=[\w~])\^\d+(?!\w))', re.S)


class MarkWarning(UserWarning):
    """A !, ~ or =N mark could not be applied."""


class HeteronymWarning(UserWarning):
    """A known heteronym was read with its default reading (heteronyms_auto=False, the default)."""


@dataclass
class Result:
    """The phonemes of a list of words, as parallel layers.

    Per word (len(words)):
        words      the words as given (or as the text was split)
        ipa        IPA string of each word ('' for a word with nothing to read)
        source     where its reading came from: pin, spelled, lexicon, possessive,
                   compound, model, number, context, marker (word^2), inline ([[ipa]]),
                   or '' for an empty reading
    Per phoneme (all the same length):
        phonemes   the group model's tokens (IPA segments: 't͡ʃ', 'aː' is 'a' + length 2)
        stress     0 none, 1 primary, 2 secondary
        length     0 short, 1 half-long, 2 long
        tone       index into ipa.TONE_VOCAB (0 = no tone)
        word_num   index into `words`
    Gold inventory (phoneme_inventory_gold), not index-aligned with `phonemes`:
        gold_ph        token index per gold unit (one phoneme can back off to several)
        gold_phg       phoneme group (phoneme_features.GROUP_NAMES) per gold unit
        gold_ph_count  per phoneme, how many gold units it became (sums to len(gold_ph))
        gold_unmapped  phonemes with no gold token (sorted, distinct)
    About the language and the index spaces:
        approximate: the language is unknown to every model, read as 'und' (a rough guess)
        lang, group, model, tonal, needs_word_segmentation, word_segmenter,
        n_tones, n_stresses, n_lengths, n_gold_ph, n_gold_phg
    """
    lang: str
    group: str
    model: str
    words: list = field(default_factory=list)
    ipa: list = field(default_factory=list)
    source: list = field(default_factory=list)
    phonemes: list = field(default_factory=list)
    stress: list = field(default_factory=list)
    length: list = field(default_factory=list)
    tone: list = field(default_factory=list)
    word_num: list = field(default_factory=list)
    gold_ph: list = field(default_factory=list)
    gold_phg: list = field(default_factory=list)
    gold_ph_count: list = field(default_factory=list)
    gold_unmapped: list = field(default_factory=list)
    tonal: bool = False
    needs_word_segmentation: bool = False
    word_segmenter: str = None
    n_tones: int = N_TONES
    n_stresses: int = N_STRESS
    n_lengths: int = N_LENGTHS
    n_gold_ph: int = PI.N_TOKENS
    n_gold_phg: int = PF.N_GROUPS
    approximate: bool = False

    PER_PHONEME = ('phonemes', 'stress', 'length', 'tone', 'word_num', 'gold_ph_count')
    # one entry per known heteronym: word_num, word, reading (the number read, from 1), readings (their IPA),
    # by ('marker', 'context' or 'default')
    heteronyms: list = field(default_factory=list)

    PER_WORD = ('words', 'ipa', 'source')

    def to_dict(self):
        return asdict(self)

    def check(self):
        """Raise if the layers are not aligned (they always should be)."""
        n = len(self.phonemes)
        off = {k: len(getattr(self, k)) for k in self.PER_PHONEME if len(getattr(self, k)) != n}
        off.update({k: len(getattr(self, k)) for k in self.PER_WORD
                    if len(getattr(self, k)) != len(self.words)})
        if off or sum(self.gold_ph_count) != len(self.gold_ph) or len(self.gold_phg) != len(self.gold_ph):
            raise ValueError(f'misaligned layers: {off}')
        return self


# A word's reading, cached: (ipa, source, ph, stress, length, tone).
_EMPTY = ('', '', (), (), (), ())


class G2P:
    DEFAULT_CACHE_SIZE = 500_000

    def __init__(self, models_dir=None, device='auto', pins=(), cache_size=DEFAULT_CACHE_SIZE,
                 batch_size=256, decoder='ar', revision=None, fallback=True,
                 heteronyms_auto=False, heteronyms_warn=True, heteronyms_model=None):
        """device: where every model runs, the heteronym language model too. 'auto' (default) = the GPU (CUDA,
        else MPS) if there is one, else the CPU; or 'cpu', 'cuda', 'cuda:1', 'mps'.
        models_dir: a local models folder, else the Hub (see models.py; `revision`
        pins a Hub release). pins: pin files (pins.py) to load now. cache_size: word
        readings kept (least recently used dropped), 0 = no limit. fallback: read a
        language no model knows as 'und' (see above) instead of raising.
        heteronyms_auto: let a language model read each heteronym from its sentence (English;
        it needs llama-cpp-python and downloads 3.5 GB on first use, see heteronyms.py). heteronyms_warn:
        with auto off, warn (HeteronymWarning) once per heteronym read by default.
        Both are defaults that phonemize, phonemize_words and ipa can override.
        heteronyms_model: a GGUF file to use instead of the download."""
        self.fallback = fallback
        self.registry = Registry(models_dir, revision=revision)
        self.device = resolve_device(device)    # of the phoneme models
        self._requested_device = str(device)    # of the language model: 'auto' goes by what llama.cpp can use
        self.batch_size = batch_size
        self.decoder = decoder
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.stats = Counter()
        self._models = {}                       # manifest file name -> GroupModel
        self.heteronyms = Heteronyms()
        self.heteronyms_auto = heteronyms_auto
        self.heteronyms_warn = heteronyms_warn
        self.heteronyms_model = heteronyms_model
        self._language_model = None             # loaded at the first heteronym it has to decide
        self._warned = set()                    # (lang, word) already warned about
        self._aligners = {}                     # lang -> Aligner, or None without a table
        self._tones = {}                        # lang -> the tone values its dictionary uses
        self._pins = []                         # (lang, word, ipa, replace), applied to models as they load
        for p in ([pins] if isinstance(pins, str) else pins):
            self.load_pins(p)

    # -- languages ---------------------------------------------------------

    @property
    def langs(self):
        """Every language with a model (BCP 47 codes)."""
        return self.registry.langs

    def resolve(self, lang):
        """A BCP 47 code -> the code the models use ('en-US' -> 'en', 'ron' -> 'ro'), or
        'und' for a language only the fallback model can try, or UnsupportedLanguageError."""
        if not lang:
            raise UnsupportedLanguageError('no language given')
        if lang in self.registry.by_lang and (lang != LC.UND or self.fallback):
            return lang
        try:
            canon = LC.tag_to_bcp47(LC.bcp47_to_tag(lang))
        except UnsupportedLanguageError:
            canon = None
        if canon in self.registry.by_lang:
            return canon
        m = re.fullmatch(r'([a-z]{2,3})(-[a-z0-9]{1,8})*', lang.strip().lower())
        base = m and LC.ISO_639_1.get(m.group(1), m.group(1))
        if base in LC.ANY_REGION and base in self.registry.by_lang:
            return base
        code = self._fallback_code(lang)
        if code:
            return code
        try:
            group = LC.lang_group(lang)
        except UnsupportedLanguageError:
            group = None
        why = (f'its group ({group}) has no model' if group and group not in self.registry.manifest['groups']
               else 'no model reads it')
        base = lang.strip().lower().split('-')[0]
        if base in LC.TAG_TO_ISO:                # 'ger' -> de
            base = LC.tag_to_bcp47(base).split('-')[0]
        base = LC.ISO_639_1.get(base, base)
        near = [l for l in self.langs if l.split('-')[0] == base]
        raise UnsupportedLanguageError(f'{lang!r}: {why}. ' + (f'Use one of: {", ".join(near)}' if near else
                                       f'{len(self.langs)} languages have a model: see G2P().langs'))

    def _fallback_code(self, lang):
        """The code the fallback model reads `lang` with: its own, 'und', or None if it should
        not read it: no fallback model, not a language code ('english'), an unknown variant of a
        language that has a group model ('en-AU': use 'en'), a language written in Han characters."""
        fb = self.registry.fallback
        m = re.fullmatch(r'([a-z]{2,3})(-[a-z0-9]{1,8})*', lang.strip().lower())
        if not fb or not m:
            return None
        key = lang.strip().lower()
        base = LC.SCRIPT_ISO.get(key, m.group(1))
        if key in LC.TAG_TO_ISO or base in LC.TAG_TO_ISO:     # dictionary tags and ISO 639-2/B: ger, bur
            code = LC.tag_to_bcp47(key if key in LC.TAG_TO_ISO else base)
        else:
            code = LC.ISO_639_1.get(base, base)
        code = LC.FALLBACK_ALIASES.get(code, code)
        if self.registry.by_lang.get(code, ('fallback',))[0] != 'fallback' or base in LC.HAN_ISO:
            return None
        try:                                     # 'cmn-TW', 'hr-BA': a bridged code with a group model
            if self.registry.by_lang[LC.tag_to_bcp47(LC.bcp47_to_tag(base))][0] != 'fallback':
                return None
        except (KeyError, UnsupportedLanguageError):
            pass
        if code in fb['langs']:
            return code
        return LC.UND if self.fallback else None

    def supports(self, lang):
        """True if a model was trained on `lang` (not merely read as 'und')."""
        try:
            return self.resolve(lang) != LC.UND
        except UnsupportedLanguageError:
            return False

    def model(self, lang):
        """The GroupModel that reads `lang`, loaded on first use."""
        lang = self.resolve(lang)
        rel = self.registry.by_lang[lang][1]
        m = self._models.get(rel)
        if m is None:
            group, path = self.registry.model_for(lang)      # downloads it from the Hub if need be
            m = GroupModel.load(path, self.device)
            if list(m.vocab.tone_vocab) != list(TONE_VOCAB[:len(m.vocab.tone_vocab)]):
                raise ValueError(f'{path}: its tone vocabulary differs from ipa.TONE_VOCAB')
            if m.lexicon:                       # Mandarin is split on its own lexicon's words
                for ml in ('zh', 'zh-Hant'):
                    if ml in m.lexicon.langs:
                        WS.set_word_list(ml, m.lexicon.words(ml), f'the {ml} lexicon of {m.extra.get("name", path)}')
            for pl, w, ipa, replace in self._pins:
                if self.registry.by_lang[pl][1] == rel:
                    m.pins.add(pl, w, ipa, replace)
            self._models[rel] = m
            self.stats['models_loaded'] += 1
        return m

    def lang_info(self, lang):
        lang = self.resolve(lang)
        group, rel = self.registry.by_lang[lang]
        return {'lang': lang, 'group': group, 'model': rel.rsplit('/', 1)[-1].rsplit('.', 1)[0],
                'tonal': LC.is_tonal(lang),
                'needs_word_segmentation': LC.needs_word_segmentation(lang),
                'word_segmenter': WS.segmenter_name(lang), 'approximate': lang == LC.UND}

    # -- pins ------------------------------------------------------------------

    def pin(self, lang, word, ipa, replace=False):
        """Fix the reading of `word` in `lang` (pins.py). Checked now: PinError for a
        sound the language's model has no token for."""
        lang = self.resolve(lang)
        self.model(lang).pins.add(lang, word, ipa, replace)
        self._pins.append((lang, word, ipa, replace))
        self._drop_cached(lang)

    def unpin(self, lang, word):
        lang = self.resolve(lang)
        self.model(lang).pins.remove(lang, word)
        self._pins = [p for p in self._pins if not (p[0] == lang and p[1] == word)]
        self._drop_cached(lang)

    def load_pins(self, path):
        """Read a pin file (any languages; PinError with file:line on a bad line)."""
        for n, row in read_pin_file(path):
            if isinstance(row, PinError):
                raise PinError(f'{path}:{n}: {row}')
            try:
                self.pin(*row)
            except (PinError, UnsupportedLanguageError) as e:
                raise PinError(f'{path}:{n}: {e}') from None

    # -- cache -----------------------------------------------------------------

    def cache_clear(self):
        self.cache.clear()

    def _drop_cached(self, lang):
        for k in [k for k in self.cache if k[0] == lang]:
            del self.cache[k]

    def _put(self, key, value):
        self.cache[key] = value
        if self.cache_size and len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
            self.stats['cache_evictions'] += 1

    # -- reading words ---------------------------------------------------------

    def _read(self, words, lang, opts):
        """Words (no digits) of one language -> their readings, through the cache."""
        out, todo = {}, []
        for w in dict.fromkeys(words):
            key = (lang, w, opts)
            if key in self.cache:
                self.cache.move_to_end(key)
                out[w] = self.cache[key]
                self.stats['cache_hits'] += 1
            else:
                todo.append(w)
        if todo:
            dictionary, rules, pins = opts
            m = self.model(lang)
            if self.registry.by_lang[lang][0] == 'fallback':    # a script it has no letters of (Han, ...)
                for w in todo:
                    norm = TN.normalize_word(w, lang)
                    known = (dictionary and m.lexicon and m.lexicon.get(norm, lang)) or (pins and m.pins.get(w, norm, lang))
                    if not known and not m.readable(w, lang):
                        self._put((lang, w, opts), _EMPTY)
                        out[w] = _EMPTY
                        self.stats['source_unreadable'] += 1
                todo = [w for w in todo if w not in out]
            for w, r in zip(todo, m.phonemize(todo, lang, decoder=self.decoder, batch_size=self.batch_size,
                                              use_lexicon=dictionary, use_pins=pins, use_rules=rules)):
                v = (r['ipa'], r['source'], tuple(r['ph']), tuple(r['stress']), tuple(r['length']),
                     tuple(r['tone']))
                self._put((lang, w, opts), v)
                out[w] = v
                self.stats['source_' + r['source']] += 1
            self.stats['cache_misses'] += len(todo)
        return out

    def _readings(self, words, lang, opts):
        """Words of one language -> one reading per word; numbers read out."""
        spoken = {w: TN.verbalize(w, lang) for w in set(words) if TN.has_digit(w)}
        plain = [p for w in words for p in spoken.get(w, [w]) if p]
        got = self._read(plain, lang, opts) if plain else {}
        out = []
        for w in words:
            if not w:
                out.append(_EMPTY)
            elif w in spoken:
                parts = [got[p] for p in spoken[w] if p]
                if not parts:
                    out.append(_EMPTY)
                    continue
                out.append((' '.join(p[0] for p in parts), 'number',
                            *(tuple(x for p in parts for x in p[k]) for k in range(2, 6))))
            else:
                out.append(got[w])
        return out

    def variants(self, word, lang):
        """The readings of a word, in the order word^1, word^2, ... number them: its pins,
        else the heteronym table's (default first), else the dictionary's."""
        lang = self.resolve(lang)
        m = self.model(lang)
        norm = TN.normalize_word(word, lang)
        pinned = m.pins.get(word, norm, lang)
        if pinned:
            return [m.vocab.to_ipa(v) for v in pinned]
        known = self.heteronyms.readings(lang, norm)
        if known:
            return known
        return [m.vocab.to_ipa(v) for v in (m.lexicon.get(norm, lang) if m.lexicon else None) or ()]

    def tones(self, lang):
        """The tone values (as =N marks them) the dictionary of `lang` uses; empty for a language without tone."""
        lang = self.resolve(lang)
        if lang not in self._tones:
            m = self.model(lang)
            found = set()
            if m.lexicon and m.lexicon.size(lang):
                ids = set(m.lexicon._table(lang)['\0arrays'][1].tolist())
                found = {m.vocab.tone_vocab[m.vocab.marker_tone[i]] for i in ids if i in m.vocab.marker_tone}
            self._tones[lang] = frozenset(found)
        return self._tones[lang]

    def _unknown_tones(self, text, lang):
        """Warn for each letter=N that stays text: `lang` has no tone, or not that one."""
        for _, _, v in MK.tone_candidates(text):
            tones = self.tones(lang)
            if v not in tones:
                why = f'its tones are {", ".join(sorted(tones))}' if tones else 'this language has no tones'
                warnings.warn(f'={v} is read as text: {why}', MarkWarning, 4)

    def _mark(self, lang, word, plain, marks, reading):
        """A reading with the marks of its word applied to the layers and the IPA string."""
        if lang not in self._aligners:
            self._aligners[lang] = Aligner.load(lang)
        vocab = self.model(lang).vocab
        ph, st, ln, tn = reading[2], list(reading[3]), list(reading[4]), list(reading[5])
        if reading[1] in ('number', 'spelled', 'inline'):
            failed = [f'a {reading[1]} reading takes no marks']
        else:
            norm = TN.normalize_word(plain, lang)
            placed = [(k, len(TN.normalize_word(plain[:i + 1], lang)) - 1,
                       TONE_VOCAB.index(v) if v else None) for k, i, v in marks]
            failed = MK.apply(placed, norm, ph, st, ln, tn, self._aligners[lang], lang)
        for why in dict.fromkeys(failed):
            warnings.warn(f'{word!r}: mark ignored, {why}', MarkWarning, 4)
        if (st, ln, tn) == (list(reading[3]), list(reading[4]), list(reading[5])):
            return reading
        ipa = vocab.to_ipa(vocab.encode_target(ph, st, ln, tn))
        return (ipa, reading[1], ph, tuple(st), tuple(ln), tuple(tn))

    def _from_ids(self, lang, ids, source):
        vocab = self.model(lang).vocab
        ph, st, ln, tn = vocab.decode_target(ids)
        return (vocab.to_ipa(ids), source, tuple(ph), tuple(st), tuple(ln), tuple(tn))

    def _chooser(self):
        """The language model of heteronyms_auto, loaded when the first question comes."""
        g2p = self

        class Lazy:
            def choose(self, *question):
                if g2p._language_model is None:
                    g2p._language_model = LanguageModel(g2p.heteronyms_model, g2p._requested_device)
                return g2p._language_model.choose(*question)
        return Lazy()

    def _words(self, words, lang, opts, auto=None, warn=None):
        """Words of one language, markup and all -> (their readings, the heteronym report)."""
        auto = self.heteronyms_auto if auto is None else auto
        warn = self.heteronyms_warn if warn is None else warn
        dictionary, rules, _ = opts
        plain, picks, inline, marked = list(words), {}, {}, {}
        tones = self.tones(lang) if any('=' in w for w in words) else ()
        for i, w in enumerate(words):
            whole = _INLINE.fullmatch(w)
            if whole:
                inline[i], plain[i] = ''.join(whole[1].split()), ''
                continue
            m = _PICK.search(w)
            if m and m.end() == len(w):
                plain[i], picks[i] = w[:m.start()], int(m[1])
            bare, marks = MK.extract(plain[i], tones)
            if marks:
                plain[i], marked[i] = bare, marks
            if '=' in bare:
                self._unknown_tones(bare, lang)
        readings = list(self._readings(plain, lang, opts))
        table = self.heteronyms.table.get(lang)
        asked = set()
        if dictionary and rules and table:
            readings, asked = self.heteronyms.apply(self.model(lang), lang, plain, readings,
                                                    self._chooser() if auto else None)

        for i, ipa in inline.items():
            try:
                readings[i] = self._from_ids(lang, self.model(lang).pins.encode(lang, ipa), 'inline')
            except PinError as e:
                raise PinError(f'[[{ipa}]]: {e}') from None
        report = []
        for i, w in enumerate(plain):
            if not w:
                continue
            source = readings[i][1]
            if i in picks:
                choices = self.variants(w, lang)
                n = picks[i]
                if not 1 <= n <= len(choices):
                    warnings.warn(f'{w}^{n}: {w!r} has {len(choices)} reading(s); ignored', HeteronymWarning, 3)
                    continue
                norm = TN.normalize_word(w, lang)
                ids = self.heteronyms.ids(self.model(lang), lang, norm, choices[n - 1])
                pinned = self.model(lang).pins.get(w, norm, lang)
                ids = pinned[n - 1] if pinned else ids
                if ids is None:
                    continue
                readings[i] = self._from_ids(lang, ids, 'marker')
                by = 'marker'
            else:
                if not table or source not in ('lexicon', 'context') or (len(w) > 1 and w.isupper()):
                    continue
                choices = self.heteronyms.readings(lang, TN.normalize_word(w, lang))
                # the model may pick what the dictionary already lists first: the source then stays 'lexicon'
                by = 'context' if i in asked else 'default'
            if len(choices) < 2:
                continue
            got = readings[i][0]
            n = choices.index(got) + 1 if got in choices else 1
            report.append({'word_num': i, 'word': w, 'reading': n, 'readings': list(choices), 'by': by})
            if warn and not auto and by == 'default' and (lang, w.lower()) not in self._warned:
                self._warned.add((lang, w.lower()))
                others = ', '.join(f'{w}^{k} {x}' for k, x in enumerate(choices, 1) if k != n)
                warnings.warn(f'heteronym {w!r} read as {got}; {len(choices) - 1} other reading(s): {others}',
                              HeteronymWarning, 3)
        for i, marks in marked.items():
            readings[i] = self._mark(lang, words[i], plain[i], marks, readings[i])
        return readings, report

    # -- public ------------------------------------------------------------------

    def split(self, text, lang):
        """Text -> words, as phonemize splits it (word_segmentation.segment, case kept)."""
        lang = self.resolve(lang)
        if lang in ('zh', 'zh-Hant'):
            self.model(lang)                    # registers the word list of the segmenter
        if '^' not in text and '[[' not in text:
            return self._segment(text, lang)
        words, plain = [], ''
        for k, piece in enumerate(_MARKUP.split(text)):
            if not k % 2:                                   # text between the marks
                plain += piece
                continue
            done = self._segment(plain, lang) if plain.strip() else []
            plain = ''
            if piece.startswith('[['):
                words += done + [piece]
                continue
            last = MK.extract(done[-1], self.tones(lang))[0] if done else ''
            if last and not TN.has_digit(last) and len(self.variants(last, lang)) > 1:
                words += done[:-1] + [done[-1] + piece]
            else:                                           # x^2: not a pick, read as before
                words += done
                plain = piece[1:]
        return words + (self._segment(plain, lang) if plain.strip() else [])

    def _segment(self, text, lang):
        """Text -> words, each keeping its !, ~ and =N marks."""
        if not any(c in text for c in '!~='):
            return WS.segment(text, lang, lower=False)
        bare, marks = MK.extract(text, self.tones(lang) if '=' in text else ())
        if '=' in bare:
            self._unknown_tones(bare, lang)
        words = WS.segment(bare, lang, lower=False)
        spans, at = [], 0
        for w in words:
            start = bare.find(w, at)
            spans.append(None if start < 0 else (start, start + len(w)))
            at = at if start < 0 else start + len(w)
        put = [[] for _ in words]
        for kind, pos, value in marks:
            for n, span in enumerate(spans):
                if span and span[0] <= pos < span[1]:
                    # ! goes before its letter, ~ and =N after it
                    put[n].append((pos - span[0] + (kind != MK.STRESS), kind + (value or '')))
                    break
            else:
                if kind != MK.STRESS:               # "!" before a letter that is in no word: punctuation
                    warnings.warn(f'mark {kind}{value or ""} is on no word; ignored', MarkWarning, 4)
        for n, found in enumerate(put):
            for at, mark in sorted(found, key=lambda x: x[0], reverse=True):
                words[n] = words[n][:at] + mark + words[n][at:]
        return words

    def phonemize(self, text, lang, dictionary=True, rules=True, pins=True,
                  heteronyms_auto=None, heteronyms_warn=None):
        """Free text -> Result. Unspaced scripts (th, ja, zh, yue) are word-segmented.
        In the text, word^2 picks a word's second reading, [[ipa]] is read as written, and
        b!ook / sea~ / ma=214 set stress, length and tone (marks.py)."""
        return self.phonemize_words(self.split(text, lang), lang, dictionary, rules, pins,
                                    heteronyms_auto, heteronyms_warn)

    def phonemize_words(self, words, lang, dictionary=True, rules=True, pins=True,
                        heteronyms_auto=None, heteronyms_warn=None):
        """Words (as written: case tells acronyms) -> Result."""
        lang = self.resolve(lang)
        words = list(words)
        opts = (bool(dictionary), bool(rules), bool(pins))
        readings, report = self._words(words, lang, opts, heteronyms_auto, heteronyms_warn)
        if rules and lang in CLITICS:
            for i in range(len(words) - 1):
                r = readings[i]
                new = clitic(lang, words[i], r[2], readings[i + 1][2]) if r[1] not in ('pin', 'marker', 'inline') else None
                if new:
                    readings[i] = (new, 'context', (new,), *r[3:])
        res = Result(**self.lang_info(lang), words=words, heteronyms=report)
        for wi, (ipa, source, ph, st, ln, tn) in enumerate(readings):
            res.ipa.append(ipa)
            res.source.append(source)
            res.phonemes.extend(ph)
            res.stress.extend(st)
            res.length.extend(ln)
            res.tone.extend(tn)
            res.word_num.extend([wi] * len(ph))
        unmapped = set()
        for p in res.phonemes:
            mapped = PI.map_phoneme(p)
            if mapped == [PI.UNK]:
                unmapped.add(p)
            for g in mapped:
                res.gold_ph.append(PI.TOKEN_INDEX[g])
                res.gold_phg.append(PF.GROUPS.get(g, 0))
            res.gold_ph_count.append(len(mapped))
        res.gold_unmapped = sorted(unmapped)
        self.stats['words'] += len(words)
        self.stats['phonemes'] += len(res.phonemes)
        return res

    def ipa(self, words, lang, dictionary=True, rules=True, pins=True,
            heteronyms_auto=None, heteronyms_warn=None):
        """A word -> its IPA string; a list of words -> a list of IPA strings."""
        one = isinstance(words, str)
        lang, words = self.resolve(lang), [words] if one else list(words)
        opts = (bool(dictionary), bool(rules), bool(pins))
        r, _ = self._words(words, lang, opts, heteronyms_auto, heteronyms_warn)
        return r[0][0] if one else [x[0] for x in r]

    def prefetch(self, words, lang, dictionary=True, rules=True, pins=True):
        """Read many words in one batched pass, so later calls only hit the cache.
        Words beyond the cache size are left out (they would evict each other)."""
        lang = self.resolve(lang)
        words = list(dict.fromkeys(words))
        if self.cache_size:
            words = words[:self.cache_size]
        if words:
            self._readings(words, lang, (bool(dictionary), bool(rules), bool(pins)))

    def __repr__(self):
        return (f'G2P({len(self.langs)} languages, models {self.registry.dir}, '
                f'{len(self._models)} loaded, device {self.device})')
