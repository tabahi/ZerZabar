"""Tests of the zerzabar runtime. Model tests need the models ($ZERZABAR_MODELS or a
source checkout's tmp/checkpoints/) and are skipped without them.

    python -m pytest tests/
"""
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zerzabar import word_segmentation as WS          # noqa: E402
from zerzabar.ipa import decompose_ipa                  # noqa: E402
from zerzabar.models import default_dir                 # noqa: E402
from zerzabar.vocab import render_ipa                   # noqa: E402

needs_models = pytest.mark.skipif(not default_dir(), reason='no models directory')


# -- no models needed ------------------------------------------------------------

def test_light_import():
    import subprocess
    code = 'import sys, zerzabar.lang_codes, zerzabar.word_segmentation; print("torch" in sys.modules)'
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.stdout.strip() == 'False'


@pytest.mark.parametrize('text, words', [
    ("He said 'don't' and ' left", ['he', 'said', "don't", 'and', 'left']),
    ("'Tis the season, 'em too", ["'tis", 'the', 'season', "'em", 'too']),
    ("o' the world", ["o'", 'the', 'world']),
    ("l'homme dell'anno rock'n'roll", ["l'homme", "dell'anno", "rock'n'roll"]),
    ('two-year - test -- x', ['two-year', 'test', 'x']),
    ("'Hello,' she said", ['hello', 'she', 'said']),
])
def test_quote_marks(text, words):
    assert WS.split_words(text) == words


def test_case_kept_on_request():
    assert WS.split_words('The NHS budget', lower=False) == ['The', 'NHS', 'budget']
    assert WS.segment('The NHS budget', 'en', lower=False) == ['The', 'NHS', 'budget']


@pytest.mark.parametrize('ph, tones, ipa', [
    (['l', 'ɐ', 'p', 'j', 'ɐ', 'u'], ['', '˨', '', '', '', '˧˥'], 'lɐp˨jɐu˧˥'),   # tone after a coda stop
    (['f', 'a', 'n'], ['', '˨', ''], 'fan˨'),                                     # after final consonants
    (['t', 'sʰ', 'ɐ', 't'], ['', '', '˥', ''], 'tsʰɐt˥'),
    (['h', 'a', 'ŋ', 't', 'sʰ', 'a'], ['', '˨', '˩˧', '', '', '˨˩'], 'ha˨ŋ˩˧tsʰa˨˩'),   # t sʰ is an onset
])
def test_render_tone_placement(ph, tones, ipa):
    n = len(ph)
    assert render_ipa(ph, [0] * n, [0] * n, tones) == ipa


def test_render_round_trip_cantonese():
    d = decompose_ipa('lɐp˨jɐu˧˥', lang='yue')
    assert d['segments'] == ['l', 'ɐ', 'p', 'j', 'ɐ', 'u']        # p stays a coda, not b


# -- with models -------------------------------------------------------------------

@pytest.fixture(scope='module')
def g():
    import zerzabar
    return zerzabar.G2P()


@needs_models
def test_sources_and_rules(g):
    r = g.phonemize("The NHS's two-year plan", 'en')
    assert r.source == ['lexicon', 'spelled', 'compound', 'lexicon']
    assert r.ipa[1].endswith('ɪz')                     # ess + ɪz, not ess + z
    r.check()


@needs_models
def test_options_per_call_and_cache(g):
    a = g.ipa('NHS', 'en')
    b = g.ipa('NHS', 'en', rules=False)
    assert g.ipa('NHS', 'en') == a                     # the cache keeps the two settings apart
    assert g.phonemize_words(['NHS'], 'en', rules=False).source != ['spelled'] or a == b


@needs_models
def test_numbers(g):
    r = g.phonemize('in 1984', 'en')
    assert r.source[1] == 'number' and ' ' in r.ipa[1]


@needs_models
def test_language_codes(g):
    assert g.resolve('en-US') == 'en'
    assert g.supports('pt-BR') and g.supports('ps')
    import zerzabar
    strict = zerzabar.G2P(fallback=False)
    for code in ('xx', 'und', 'tlh'):
        with pytest.raises(zerzabar.UnsupportedLanguageError):
            strict.resolve(code)


def _needs_fallback(g):
    if not g.registry.fallback:
        pytest.skip('no fallback model')


@needs_models
@pytest.mark.parametrize('code, want', [
    ('ro', 'ro'), ('ron', 'ro'), ('ro-MD', 'ro'), ('ar-EG', 'ar'), ('ara', 'ar'), ('ar-SA', 'ar'), ('iw', 'he'), ('my', 'my'),   # own tag
    ('xx', 'und'), ('tlh', 'und'), ('und', 'und'), ('pa-Arab', 'und'),                          # unknown language
    # a group model has the language (variant or code unknown), Han script, or no language code: not a guess
    ('en-AU', None), ('zh-TW', None), ('cmn-TW', None), ('hr-BA', None), ('ger', None), ('cze', None),
    ('nan', None), ('wuu', None), ('english', None), ('', None),
])
def test_fallback_codes(g, code, want):
    import zerzabar
    _needs_fallback(g)
    if want:
        assert g.resolve(code) == want
        assert g.supports(code) == (want != 'und')
    else:
        with pytest.raises(zerzabar.UnsupportedLanguageError):
            g.resolve(code)
        assert not g.supports(code)


@needs_models
def test_fallback_readings(g):
    _needs_fallback(g)
    r = g.phonemize('Bună ziua', 'ro').check()
    assert (r.lang, r.group, r.approximate) == ('ro', 'fallback', False)
    assert r.source[0] == 'lexicon' and all(r.ipa)
    assert not r.gold_unmapped
    u = g.phonemize('東京 hello', 'xx').check()
    assert (u.lang, u.approximate) == ('und', True)
    assert u.ipa[0] == '' and u.source == ['', 'model']       # no Han characters
    assert 'und' not in g.langs and 'ro' in g.langs
    assert not g.phonemize('hello', 'en').approximate
    g.pin('ro', 'Ziua', 'ˈziwa')
    try:
        assert g.phonemize_words(['Ziua'], 'ro').source == ['pin']
    finally:
        g.unpin('ro', 'Ziua')


def test_manifest_without_fallback(tmp_path):
    from zerzabar.models import MANIFEST, MANIFEST_FORMAT, Registry
    (tmp_path / MANIFEST).write_text(json.dumps({
        'format': MANIFEST_FORMAT, 'fallback': None,
        'groups': {'latin': {'default': 'latin/x.pt', 'langs': ['en'], 'finetunes': {}}}}))
    r = Registry(str(tmp_path))                        # the v0.1.0 manifest
    assert r.langs == ['en'] and r.fallback is None and r.files() == ['latin/x.pt']


@needs_models
def test_pins(g):
    before = g.ipa('islington', 'en')
    g.pin('en', 'Islington', 'ˈɪzlɪŋtən')
    try:
        r = g.phonemize_words(['Islington'], 'en')
        assert r.source == ['pin'] and r.ipa == ['ˈɪzlɪŋtən']
        assert g.phonemize_words(['Islington'], 'en', pins=False).source != ['pin']
    finally:
        g.unpin('en', 'Islington')
    assert g.ipa('islington', 'en') == before


@needs_models
@pytest.mark.parametrize('lang, text', [
    ('pt-BR', 'acabar'), ('fa', 'کتاب'), ('ar', 'كتاب'), ('yue', '我哋一齊食飯'), ('ja', '東京'), ('ru', 'мир'),
    ('vi', 'xin chào'), ('th', 'สวัสดี'), ('ko', '안녕'), ('hi', 'नमस्ते'), ('zh', '我们'), ('ps', 'سلام'),
])
def test_every_group_round_trips(g, lang, text):
    r = g.phonemize(text, lang).check()
    assert r.phonemes and all(r.ipa)
    for w, ipa in enumerate(r.ipa):                     # the IPA reads back to the same layers
        ph = [p for p, n in zip(r.phonemes, r.word_num) if n == w]
        tag = {'yue': 'yue', 'zh': 'zho-s'}.get(lang)
        assert decompose_ipa(ipa.replace(' ', ''), lang=tag)['segments'] == ph


@needs_models
def test_srt(g):
    from zerzabar.srt import phonemize_srt
    d = tempfile.mkdtemp()
    src, dst = os.path.join(d, 'x.srt.json'), os.path.join(d, 'x.gs.json')
    with open(src, 'w') as f:
        json.dump({'lang': 'eng-us', 'segments': [{'start': 0, 'end': 1, 'text': 'hello world',
                                                     'trim': [0.4, 0.4]}]}, f)
    out = phonemize_srt(g, src, dst)
    seg = out['segments'][0]
    assert out['lang'] == 'en' and seg['phonemes'][0] == seg['phonemes'][-1] == 'SIL'
    assert sum(seg['gold_ph_count']) == len(seg['gold_ph'])


def test_numbers_fallback_languages():
    """Languages only the fallback model reads, where num2words has them."""
    from zerzabar.text_normalization import verbalize
    for lang in ('bn', 'he', 'kn', 'lv', 'te', 'tg', 'ar', 'ro'):
        for n in ('0', '12', '1984', '2.5', '007'):
            assert verbalize(n, lang), (lang, n)
    assert verbalize('12', 'lv') == ['divpadsmit']
    assert verbalize('1,234', 'bn') == verbalize('1234', 'bn')      # ',' groups, '.' is the decimal point
    assert verbalize('12', 'jv') == []                              # no number table


@needs_models
def test_one_letter_words(g):
    """Words, not letter names or abbreviations (к конь, с сентябрь): sources/own_readings.tsv."""
    for lang, words, ipa in (('ru', 'к с в д ю', 'k s v d ju'), ('pl', 'i w z', 'i v z'), ('cs', 'k s v z', 'k s v z'),
                             ('sk', 'a k s v z', 'ˈa k s v z'), ('be', 'з', 'z'), ('en', 'a', 'ə'), ('nl', 't s n', 'ət s ən'),
                             ('es-419', 'a', 'a'), ('hy', 'և', 'jɛv'), ('ps', 'د', 'də'),
                             ('zh', '的 不 大 能 会', 'dɤ˧ bu˥˩ da˥˩ nɤŋ˧˥ xweɪ˥˩'), ('yue', '佢 唔', 'kʰɵy˩˧ m̩˨˩')):
        assert g.ipa(words.split(), lang) == ipa.split(), lang


@needs_models
def test_preposition_voicing(g):
    """A one-letter Slavic preposition takes the voicing of the next word."""
    for lang, text, ipa in (('ru', 'к дому', 'ɡ'), ('ru', 'к школе', 'k'), ('ru', 'с братом', 'z'), ('ru', 'с вами', 's'),
                            ('ru', 'в школе', 'f'), ('ru', 'В доме', 'v'), ('pl', 'w szkole', 'f'), ('pl', 'w domu', 'v'),
                            ('cs', 'k babičce', 'ɡ'), ('be', 'з кнігай', 's'), ('hbs', 's bratom', 'z')):
        r = g.phonemize(text, lang)
        assert (r.check().ipa[0], r.phonemes[0]) == (ipa, ipa), text
        assert g.phonemize(text, lang, rules=False).source[0] == 'lexicon'
    assert g.phonemize('к дому', 'ru').source == ['context', 'lexicon']
    assert g.phonemize('к', 'ru').ipa == ['k']
    import zerzabar
    own = zerzabar.G2P()
    own.pin('ru', 'к', 'k')
    assert own.phonemize('к дому', 'ru').ipa[0] == 'k'          # a pin wins
