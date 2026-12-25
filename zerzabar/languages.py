"""Which languages ZerZabar reads, without loading a model or importing torch.

G2P is a Languages, so every method here is also a method of G2P. On its own it is
the cheap way to ask what a language code resolves to, when no text is to be read:

    from zerzabar import Languages
    L = Languages()                  # the manifest only (a few kB), no torch, no model files
    L.supports('pt-BR')              # True: a model was trained on it
    L.supports('xh')                 # False: only the fallback model would try it, as 'und'
    L.resolve('en-US')               # 'en', the code the models use
    L.langs                          # every language with a model
    L.lang_info('zh')                # its group, model file, tone and word segmentation

The arguments are G2P's (models.py): `models_dir`, `revision`, `offline`, `hf_token`,
and `fallback` (False: a language only the fallback model could try is not resolved
at all, so supports() and resolve() treat it as unsupported).
"""
import re

from . import lang_codes as LC
from . import word_segmentation as WS
from .models import Registry

UnsupportedLanguageError = LC.UnsupportedLanguageError


class Languages:
    """lang -> the model that reads it, from the manifest alone."""

    def __init__(self, models_dir=None, revision=None, fallback=True, offline=False, hf_token=None):
        self.fallback = fallback
        self.registry = Registry(models_dir, revision=revision, offline=offline, hf_token=hf_token)

    @property
    def langs(self):
        """Every language with a model (BCP 47 codes)."""
        return self.registry.langs

    def resolve(self, lang):
        """A BCP 47 code -> the code the models use ('en-US' -> 'en', 'ron' -> 'ro'), or
        'und' for a language only the fallback model can try, or UnsupportedLanguageError."""
        if not lang:
            raise UnsupportedLanguageError('no language given')
        if LC.normalize_iso(lang) in LC.DROPPED_ISO:
            raise UnsupportedLanguageError(f'{lang!r}: no longer supported')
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

    def lang_info(self, lang):
        lang = self.resolve(lang)
        group, rel = self.registry.by_lang[lang]
        return {'lang': lang, 'group': group, 'model': rel.rsplit('/', 1)[-1].rsplit('.', 1)[0],
                'tonal': LC.is_tonal(lang),
                'needs_word_segmentation': LC.needs_word_segmentation(lang),
                'word_segmenter': WS.segmenter_name(lang), 'approximate': lang == LC.UND}

    def __repr__(self):
        return f'{type(self).__name__}({len(self.langs)} languages, models {self.registry.dir})'
