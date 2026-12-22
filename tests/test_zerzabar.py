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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))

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


def test_heteronym_table():
    """The table and its descriptions need no model."""
    from zerzabar.heteronyms import Heteronyms
    h = Heteronyms()
    assert h.table['en']['record'] == {'noun': 'ɹˈɛkɝd', 'verb': 'ɹɪkˈɔɹd'}
    assert h.readings('en', 'learned')[0] == 'ɫɝnd'
    assert h.readings('fr', 'est') == ['ɛ', 'ɛst'] and h.readings('fr', 'président')[0] == 'pʁezidɑ̃'
    for lang in h.langs():
        for word in h.table[lang]:
            described = h.described(lang, word)
            assert all(text for _, text in described), word       # every reading can be put to the model
            assert len({text for _, text in described}) == len(described), word


class _Asked:
    """Stands in for the language model: answers with the second reading and keeps the questions."""

    def __init__(self):
        self.questions = []

    def choose(self, lang, sentence, word, descriptions):
        self.questions.append((sentence, word, len(descriptions)))
        return 1


@needs_models
def test_heteronyms():
    """Off by default: the usual reading. Auto: the model is asked about the word in its sentence."""
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('he has read', 'en').ipa[2] == 'ɹˈid' and off._language_model is None
    own = zerzabar.G2P(heteronyms_auto=True)
    own._language_model = model = _Asked()
    r = own.phonemize('He has read it', 'en').check()
    assert r.ipa[2] == 'ɹˈɛd' and r.source[2] == 'context'
    assert model.questions == [('He has [read] it', 'read', 2)]
    assert [(h['reading'], h['by']) for h in r.heteronyms] == [(2, 'context')]
    assert own.ipa('read', 'en') == 'ɹˈid' and len(model.questions) == 1        # a word on its own is not asked
    assert own.phonemize('to read', 'en', rules=False).ipa[1] == off.ipa('read', 'en', rules=False)
    own.pin('en', 'read', 'ɹˈid')
    assert own.phonemize('he has read', 'en').ipa[2] == 'ɹˈid' and len(model.questions) == 1    # a pin wins


@pytest.mark.parametrize('text, word, sense', [
    ('This subject is hard', 'subject', 'noun'), ('They subject him to tests', 'subject', 'verb'),
    ('I suspect the butler', 'suspect', 'verb'), ('The suspect ran', 'suspect', 'noun'),
    ('We record the show', 'record', 'verb'), ('He broke the first record', 'record', 'noun'),
    ('We will present the plan', 'present', 'verb'), ('At present it works', 'present', 'noun'),
    ('It took two separate trips', 'separate', None), ('You must separate them', 'separate', 'verb'),
    ('She objects to it', 'objects', 'verb'), ('The objects fell', 'objects', 'noun'),
    ('They say that progress is slow', 'progress', 'noun'), ('We progress slowly', 'progress', 'verb'),
])
def test_noun_or_verb_by_the_neighbours(g, text, word, sense):
    """record, subject, estimate ...: by the words around when they settle it, else the default reading, left open."""
    r = g.phonemize(text, 'en', heteronyms_warn=False)
    i = r.words.index(word)
    assert r.ipa[i] == g.heteronyms.table['en'][word][sense or 'noun']
    assert [h['by'] for h in r.heteronyms if h['word_num'] == i] == ['context' if sense else 'default']


@pytest.mark.parametrize('text, word, ipa', [
    ('We use those forms', 'use', 'jˈuz'), ('You can use my phone', 'use', 'jˈuz'), ('the use of force', 'use', 'jˈus'),
    ('They make use of it', 'use', 'jˈus'), ('She uses a pen name', 'uses', 'jˈuzəz'), ('It has many uses', 'uses', 'jˈusəz'),
    ("They saw the farmer's house", 'house', 'hˈaʊs'), ('The hall can house two hundred guests', 'house', 'hˈaʊz'),
    ('Please close the door', 'close', 'kɫˈoʊz'), ('They live close to the school', 'close', 'kɫˈoʊs'),
    ('Excuse me', 'Excuse', 'ɪkskjˈuz'), ('He has no excuse', 'excuse', 'ɪkskjˈus'), ('I am tired of your excuses', 'excuses', 'ɪkskjˈusɪz'),
])
def test_s_or_z_by_the_neighbours(g, text, word, ipa):
    """use, house, close ...: s as a noun, z as a verb, read from the words around without a model (voicing.py)."""
    r = g.phonemize(text, 'en', heteronyms_warn=False)
    i = r.words.index(word)
    assert r.ipa[i] == ipa
    assert [h['by'] for h in r.heteronyms if h['word_num'] == i] == ['context']


@needs_models
def test_houses_has_one_reading(g):
    """The plural noun and the verb are both said with z, so it is no heteronym; the lexicon lists s first."""
    for text in ('The building houses a small library', 'They built more houses', 'houses'):
        r = g.phonemize(text, 'en', heteronyms_warn=False)
        assert r.ipa[r.words.index('houses')] == 'hˈaʊzɪz'
        assert not r.heteronyms


@needs_models
def test_french_heteronyms():
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('il est le président', 'fr').ipa[1:] == ['ɛ', 'lə', 'pʁezidɑ̃']
    assert off.ipa('intentions', 'fr') == 'ɛ̃tɑ̃sjɔ̃'                        # the dictionary had only the verb's
    assert off.ipa('un', 'fr') == 'œ̃' and off.ipa('fils^2', 'fr') == 'fil'       # fil: not in the dictionary
    own = zerzabar.G2P(heteronyms_auto=True)
    own._language_model = model = _Asked()
    r = own.phonemize('les poules couvent', 'fr').check()
    assert r.ipa[2] == 'kuv' and r.source[2] == 'context'
    assert own.phonemize('il n\'y en a plus', 'fr').ipa[-1] == 'ply' and len(model.questions) == 1    # LM_SKIP


@needs_models
def test_urdu_heteronyms():
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('حکومت کا دور', 'ur').ipa[1:] == ['kaː', 'dˈɔːr']
    assert off.ipa('کو', 'ur') == 'kˈoː' and off.ipa('قسم^2', 'ur') == 'qˈʌsəm'
    assert off.ipa('اس', 'ur') == 'ɪs' and off.ipa('اس^2', 'ur') == 'ʊs'       # two readings, not in the table
    for word in off.heteronyms.table['ur']:                  # the default is used only for a lexicon word
        assert off.phonemize(word, 'ur').source == ['lexicon'], word
    own = zerzabar.G2P(heteronyms_auto=True)
    own._language_model = model = _Asked()
    r = own.phonemize('خدا کی قسم', 'ur').check()
    assert r.ipa[2] == 'qˈʌsəm' and r.source[2] == 'context'
    assert own.phonemize('اس نے کام کیا', 'ur').ipa[-1] == 'kɪjˈaː' and len(model.questions) == 1    # LM_SKIP


@needs_models
def test_mandarin_readings_and_heteronyms():
    """Frequent characters had an arbitrary first reading (区 oʊ, 体 bən, 万 mɔ); compounds the dictionary lacked."""
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('区 体 万 队 北', 'zh').ipa == ['tɕʰy˥˥', 'tʰi˨˩˦', 'wan˥˩', 'dweɪ˥˩', 'beɪ˨˩˦']
    assert off.phonemize('區 體 萬 隊', 'zh-Hant').ipa == ['tɕʰy˥˥', 'tʰi˨˩˦', 'wan˥˩', 'dweɪ˥˩']
    assert off.split('重庆和长沙', 'zh') == ['重庆', '和', '长沙']
    assert off.ipa('重庆', 'zh') == 'ʈʂʰʊ˧˥ŋtɕʰɪŋ˥˩' and off.ipa('长^2', 'zh') == 'd͡ʐɑŋ˨˩˦'
    assert off.ipa('著', 'zh-Hant') == 'd͡ʐɤ˧'                # the particle, 着 in simplified characters
    for lang in ('zh', 'zh-Hant'):
        for word in off.heteronyms.table[lang]:
            assert off.phonemize(word, lang).source == ['lexicon'], word
    own = zerzabar.G2P(heteronyms_auto=True)
    own._language_model = model = _Asked()
    own.phonemize('他还了书', 'zh')
    assert len(model.questions) == 1 and '他[还]了书' in str(model.questions[0])       # shown without spaces
    own.phonemize('快乐的乐', 'zh')
    assert len(model.questions) == 1                                                  # LM_SKIP


@needs_models
def test_russian_readings_and_heteronyms():
    """ё printed as е was read by the network (еще jeɕːe); frequent words had an arbitrary first reading (все, уже, города)."""
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    for ye, yo in (('еще', 'ещё'), ('ее', 'её'), ('идет', 'идёт'), ('самолет', 'самолёт'), ('объем', 'объём')):
        assert off.ipa(ye, 'ru') == off.ipa(yo, 'ru'), ye
    assert off.phonemize('все уже после', 'ru').ipa == ['fsʲe', 'ʊʐɛ', 'posʲlʲe']
    assert off.phonemize('центр города', 'ru').ipa[1] == 'ɡorədə' and off.ipa('города^2', 'ru') == 'ɡərɐda'
    for word in off.heteronyms.table['ru']:
        assert off.phonemize(word, 'ru').source == ['lexicon'], word
        assert off.ipa(word, 'ru') == off.heteronyms.readings('ru', word)[0], word
    own = zerzabar.G2P(heteronyms_auto=True)
    own._language_model = model = _Asked()
    r = own.phonemize('эти страны', 'ru').check()
    assert r.ipa[1] == 'stranɨ' and r.source[1] == 'context' and len(model.questions) == 1


def test_yo_spelled_as_ye():
    from training.lexicon import spell_yo_as_ye
    words = {'идёт': [[1]], 'всё': [[2]], 'все': [[3]]}
    assert spell_yo_as_ye(words) == 1 and words == {'идёт': [[1]], 'идет': [[1]], 'всё': [[2]], 'все': [[3]]}


@needs_models
def test_heteronyms_language_model():
    """The real model, where llama-cpp-python is installed and the file is already downloaded."""
    pytest.importorskip('llama_cpp')
    hub = pytest.importorskip('huggingface_hub')
    from zerzabar import heteronyms as H
    path = os.environ.get('ZERZABAR_LM') or hub.try_to_load_from_cache(H.LM_REPO, H.LM_FILE, revision=H.LM_REVISION)
    if not isinstance(path, str):
        pytest.skip('the language model is not downloaded')
    import zerzabar
    own = zerzabar.G2P(heteronyms_auto=True, heteronyms_model=path)
    assert own.phonemize('We stayed inside and read books all afternoon', 'en').ipa[4] == 'ɹˈɛd'
    assert own.phonemize('I like to read books', 'en').ipa[3] == 'ɹˈid'
    assert own.phonemize('The wire is made of lead', 'en').ipa[5] == 'ɫˈɛd'
    assert own.phonemize('Les poules couvent leurs œufs', 'fr').ipa[2] == 'kuv'
    assert own.phonemize('خدا کی قسم میں سچ بول رہا ہوں', 'ur').ipa[2] == 'qˈʌsəm'
    assert own.phonemize('Он повесил на дверь замок', 'ru').ipa[4] == 'zɐmok'
    r = own.phonemize('我借的书已经还了', 'zh')
    assert r.ipa[r.words.index('还')] == 'xwan˧˥'


@needs_models
def test_heteronym_picks_and_inline_ipa(g):
    """word^N picks a reading, [[ipa]] is read as written; both win over the context."""
    r = g.phonemize('to read^2 the bass^2', 'en').check()
    assert r.words == ['to', 'read^2', 'the', 'bass^2']
    assert r.ipa[1] == 'ɹˈɛd' and r.ipa[3] == 'bˈæs' and r.source[1] == r.source[3] == 'marker'
    assert [(h['word'], h['reading'], h['by']) for h in r.heteronyms] == [('read', 2, 'marker'), ('bass', 2, 'marker')]
    assert g.variants('read', 'en') == ['ɹˈid', 'ɹˈɛd'] and g.ipa('read^2', 'en') == 'ɹˈɛd'
    r = g.phonemize('say [[ˈɹɛkɝd]] now', 'en').check()
    assert r.ipa[1] == 'ɹˈɛkɝd' and r.source[1] == 'inline'
    assert g.split('x^2', 'en') == ['x', '2']                     # not a word with readings: as before


@needs_models
def test_heteronym_warnings():
    """With auto off (the default), a known heteronym read by default warns once; a pick does not."""
    import warnings
    import zerzabar
    own = zerzabar.G2P()
    with pytest.warns(zerzabar.HeteronymWarning, match=r'read\^2'):
        assert own.phonemize('to read', 'en').ipa[1] == 'ɹˈid'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        own.phonemize('to read', 'en')                             # once per word
        own.phonemize('to object^1', 'en')
        own.ipa('use', 'en', heteronyms_auto=True)                # a word on its own needs no model
        own.phonemize('the live show', 'en', heteronyms_warn=False)
    with pytest.warns(zerzabar.HeteronymWarning, match='ignored'):
        own.phonemize('read^9', 'en')


def test_letter_alignment():
    """Which sounds each letter stands for (align.py); needs no model. Scored on hand-written alignments."""
    from build_alignment import load_gold
    from zerzabar.align import Aligner
    a = Aligner.load('en')
    assert a.align('study', ['s', 't', 'ə', 'd', 'i']) == [[0], [1], [2], [3], [4]]
    assert a.align('phase', ['f', 'e', 'ɪ', 'z']) == [[0], [0], [1, 2], [3], [3]]
    assert Aligner.load('xx') is None
    gold = load_gold(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'alignment_en.txt'))
    n = right = 0
    for word, ph, want in gold:
        for w, g in zip(want, a.align(word, ph)):
            if w:
                n, right = n + 1, right + bool(g and g[0] in w)
    assert right / n > 0.97


@pytest.mark.parametrize('lang', ['fr', 'es', 'de', 'ru', 'ar', 'ur'])
def test_letter_alignment_other_languages(lang):
    from build_alignment import load_gold
    from zerzabar.align import Aligner
    a = Aligner.load(lang)
    n = right = 0
    for word, ph, want in load_gold(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                                                 f'alignment_{lang}.txt')):
        for w, got in zip(want, a.align(word, ph)):
            if w:
                n, right = n + 1, right + bool(got and got[0] in w)
    assert right / n > 0.96


def test_mark_extraction():
    from zerzabar.marks import extract
    assert extract('b!ook sea~') == ('book sea', [('!', 1, None), ('~', 7, None)])
    assert extract('ma=55', ('55',)) == ('ma', [('=', 1, '55')])
    assert extract('ma=55') == ('ma=55', [])                       # a language without that tone
    assert extract('Stop! ~5') == ('Stop! ~5', [])                 # punctuation


def test_marks_set_the_layers(g):
    def one(word, lang='en'):
        return g.phonemize(word, lang).check()
    assert one('b~ook').ipa == ['bːˈʊk']                           # the marked letter, consonant or not
    assert one('boo~k').ipa == ['bˈʊːk']
    assert one('re!cord').ipa != one('record').ipa
    assert one('re!cord').stress.count(1) == 1                     # the primary stress moves
    assert one('!Study').ipa == ['ˈstədi']                         # a consonant takes it if marked
    assert one('lan!e').ipa == ['ɫˈeɪn']                           # silent e: the vowel
    assert one('thou!gh').ipa == ['ðˈoʊ']                          # silent gh, stress on the diphthong's start
    assert one('rec!ord').ipa == ['ɹɛkˈɝd']                        # o and r share ɝ, a vowel
    assert one('butt!er').ipa == ['bətˈɝ']
    r = one('妈=214', 'zh')
    assert r.ipa == ['ma˨˩˦'] and r.words == ['妈=214']
    assert one('ma=35', 'vi').ipa == ['ma˧˥']


def test_marks_that_do_not_apply(g):
    from zerzabar import MarkWarning
    with pytest.warns(MarkWarning, match='no tones'):
        assert g.phonemize('x=55', 'en').words == ['x', '55']      # read as before
    with pytest.warns(MarkWarning, match='its tones are'):
        g.phonemize('妈=99', 'zh')
    with pytest.warns(MarkWarning, match='table'):
        assert g.phonemize('ci!ao', 'it').words == ['ci!ao']
    assert g.phonemize('Stop! "No".', 'en').words == ['Stop', 'No']


def test_german_dictionary_repairs():
    from training.preprocessing.german import repair
    for word, was, now in (('seite', 'zˈəiːtə', 'zˈaɪtə'), ('lassen', 'lˈaszən', 'lˈasən'), ('tiefe', 'tˈiːfə', 'tˈiːfə'),
                           ('stellen', 'ʃtˈɛllən', 'ʃtˈɛlən'), ('mannschaft', 'mˈannstshaft', 'mˈanʃaft'),
                           ('weitere', 'vˈəiːtɐ̯ə', 'vˈaɪtəɾə'), ('beinhaltet', 'bəʔˈɪnhaltət', 'bəʔˈɪnhaltət'),
                           ('völlig', 'vˈœllɪç', 'fˈœlɪç'), ('krankheit', 'kɾaŋkˈəiːt', 'kɾaŋkhˈaɪt'),
                           ('diese', 'dˈiəsə', 'dˈiːsə'), ('steht', 'ʃtˈet', 'ʃtˈeːt'), ('retten', 'ɾkˈɛtən', 'ɾˈɛtən'),
                           ('kante', 'kˈɑntə', 'kˈɑntə'), ('pulvern', 'pˈʊlvɛɾn', 'pˈʊlvɛɾn')):
        assert repair(word, was) == now, word


@needs_models
def test_german_readings():
    import zerzabar
    g = zerzabar.G2P(heteronyms_warn=False)
    for word, ipa in (('Polizei', 'poːlitsˈae'), ('zurück', 'tsuːɾˈʏk'), ('Politik', 'poːlitˈiːk'), ('beiden', 'bˈaɪdən'),
                      ('arbeitet', 'ʔˈaɾbaɪtət'), ('Hintergrund', 'hˈɪntɐɡɾʊnt'), ('jedoch', 'jeːdˈɔx'), ('es', 'ʔɛs')):
        r = g.phonemize(word, 'de')
        assert r.ipa == [ipa] and r.source == ['lexicon'], word
    assert g.phonemize('Der Weg ist weg', 'de').ipa[1::2] == ['veːk', 'vɛk']        # told apart by the capital
    assert g.variants('Weg', 'de') == g.variants('weg', 'de') == ['vɛk', 'veːk'] and g.ipa('Weg^1', 'de') == 'vɛk'


@needs_models
def test_arabic_readings():
    """The most frequent words had an arbitrary first reading (من man, هو fahuwa) or a wrong guess of the network."""
    import zerzabar
    g = zerzabar.G2P()
    assert g.phonemize('هو من هذه الدول', 'ar').ipa == ['huwa', 'min', 'haːðihi', 'adduwal']
    assert g.phonemize('التي كانت إلى حتى', 'ar').ipa == ['allatiː', 'kaːnat', 'ʔilaː', 'ħattaː']
    assert g.ipa('من^2', 'ar') == 'man'
