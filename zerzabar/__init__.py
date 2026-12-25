"""ZerZabar: grapheme-to-phoneme for 252 languages, with stress, length and tone.

    import zerzabar
    g = zerzabar.G2P()
    g.phonemize('The NHS said no.', 'en').ipa

See zerzabar/g2p.py for the API, zerzabar/models.py for where models come from,
and zerzabar/pins.py for fixing the reading of a word.

The top-level names load on first use, so `from zerzabar import lang_codes` (a
dataset loader labelling clips) does not import torch.
"""
__version__ = '0.1.7'

__all__ = ['G2P', 'Languages', 'Result', 'UnsupportedLanguageError', 'PinError', 'HeteronymWarning',
           'MarkWarning', '__version__']


def __getattr__(name):
    if name in ('G2P', 'Result'):
        from . import g2p
        return getattr(g2p, name)
    if name == 'Languages':                       # the languages without torch or a model file
        from .languages import Languages
        return Languages
    if name == 'UnsupportedLanguageError':
        from .lang_codes import UnsupportedLanguageError
        return UnsupportedLanguageError
    if name == 'HeteronymWarning':
        from .g2p import HeteronymWarning
        return HeteronymWarning
    if name == 'MarkWarning':
        from .g2p import MarkWarning
        return MarkWarning
    if name == 'PinError':
        from .pins import PinError
        return PinError
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
