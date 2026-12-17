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
next word (word_rules.clitic; source 'context').
A word with digits is read out first (text_normalization.verbalize: '1984' ->
nineteen eighty-four, one word with the IPA of each spoken word joined by
spaces; source 'number'). Results are cached per (language, word, options).

A language no group model has is read by the fallback model (models.py), if there is
one: with its own tag if it was trained on (Arabic, Romanian, ...), else as 'und', a
guess from the spelling alone; Result.approximate is then True. fallback=False turns
the 'und' readings off: such a language raises UnsupportedLanguageError.
"""
import re
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field

from . import lang_codes as LC
from . import phoneme_features as PF
from . import phoneme_inventory_gold as PI
from . import text_normalization as TN
from . import word_segmentation as WS
from .group_model import GroupModel
from .ipa import N_LENGTHS, N_STRESS, N_TONES, TONE_VOCAB
from .models import Registry
from .pins import PinError, read_pin_file
from .word_rules import CLITICS, clitic

UnsupportedLanguageError = LC.UnsupportedLanguageError


@dataclass
class Result:
    """The phonemes of a list of words, as parallel layers.

    Per word (len(words)):
        words      the words as given (or as the text was split)
        ipa        IPA string of each word ('' for a word with nothing to read)
        source     where its reading came from: pin, spelled, lexicon, possessive,
                   compound, model, number, context, or '' for an empty reading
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

    def __init__(self, models_dir=None, device='cpu', pins=(), cache_size=DEFAULT_CACHE_SIZE,
                 batch_size=256, decoder='ar', revision=None, fallback=True):
        """models_dir: a local models folder, else the Hub (see models.py; `revision`
        pins a Hub release). pins: pin files (pins.py) to load now. cache_size: word
        readings kept (least recently used dropped), 0 = no limit. fallback: read a
        language no model knows as 'und' (see above) instead of raising."""
        self.fallback = fallback
        self.registry = Registry(models_dir, revision=revision)
        self.device = device
        self.batch_size = batch_size
        self.decoder = decoder
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.stats = Counter()
        self._models = {}                       # manifest file name -> GroupModel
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

    # -- public ------------------------------------------------------------------

    def split(self, text, lang):
        """Text -> words, as phonemize splits it (word_segmentation.segment, case kept)."""
        lang = self.resolve(lang)
        if lang in ('zh', 'zh-Hant'):
            self.model(lang)                    # registers the word list of the segmenter
        return WS.segment(text, lang, lower=False)

    def phonemize(self, text, lang, dictionary=True, rules=True, pins=True):
        """Free text -> Result. Unspaced scripts (th, ja, zh, yue) are word-segmented."""
        return self.phonemize_words(self.split(text, lang), lang, dictionary, rules, pins)

    def phonemize_words(self, words, lang, dictionary=True, rules=True, pins=True):
        """Words (as written: case tells acronyms) -> Result."""
        lang = self.resolve(lang)
        words = list(words)
        readings = self._readings(words, lang, (bool(dictionary), bool(rules), bool(pins)))
        if rules and lang in CLITICS:
            for i in range(len(words) - 1):
                r = readings[i]
                new = clitic(lang, words[i], r[2], readings[i + 1][2]) if r[1] != 'pin' else None
                if new:
                    readings[i] = (new, 'context', (new,), *r[3:])
        res = Result(**self.lang_info(lang), words=words)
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

    def ipa(self, words, lang, dictionary=True, rules=True, pins=True):
        """A word -> its IPA string; a list of words -> a list of IPA strings."""
        one = isinstance(words, str)
        r = self._readings([words] if one else list(words), self.resolve(lang),
                           (bool(dictionary), bool(rules), bool(pins)))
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
