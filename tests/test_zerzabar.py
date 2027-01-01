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

# The token lists that released models were trained on: gold, and each language group's local one.
# (length, sha1 of the tokens). New tokens go at the END of a list, which passes; a token moved,
# renamed or dropped changes what every index after it means, for models and .gs.json files alike.
# After a release with new tokens, freeze the longer list here.
FROZEN_TOKENS = {
    'gold': (270, '9438371ed6dd'),
    'latin': (208, '9bdab6f4a8c9'), 'vietnamese': (45, '2269cd7189e5'), 'cyrillic': (127, '1a6d8ffa7638'),
    'other_alphabetic': (104, 'f5b819acbd16'), 'abjad': (90, '4fe834c1c431'), 'brahmic': (96, '19c5aae7ac72'),
    'cjk': (54, '22cb4f0171a0'), 'thai_khmer': (38, '415df685d165'), 'japanese': (28, 'bbf1f67959e7'),
    'burmese': (4, '6b60fa288710'),
}


@pytest.mark.parametrize('name', FROZEN_TOKENS)
def test_released_tokens_keep_their_index(name):
    import hashlib
    from zerzabar import lang_group_inventory as LGI, phoneme_inventory_gold as PI
    tokens = PI.TOKENS if name == 'gold' else LGI.tokens(name)
    n, digest = FROZEN_TOKENS[name]
    assert hashlib.sha1('\n'.join(tokens[:n]).encode('utf-8')).hexdigest()[:12] == digest


@pytest.mark.parametrize('lang, word, ipa, want', [
    ('ur', 'پہاڑی', 'pəhˈaːr.i', 'pəhˈaːɽi'), ('ur', 'پڑھانا', 'pər.hˈaːnaː', 'pəɽhˈaːnaː'), ('sd', 'ڏيندڙ', 'ɖeːndˈʌr.', 'ɖeːndˈʌɽ'),
    ('ur', 'ح', 'bar.ˈiːheː', 'bar.ˈiːheː'), ('hi', 'x', 'r.a', 'r.a'),                      # no ڑ: a syllable break
    ('ur', 'نہیں', 'nahˈiːn', 'nahˈĩː'), ('ur', 'ہوں', 'huːn', 'hũː'), ('ur', 'ہوں\u200c', 'huːn', 'hũː'), ('ur', 'ہوں’', 'huːn', 'hũː'), ('ur', 'خواں', 'xʋˈaːn', 'xʋˈãː'),
    ('ur', 'زمین', 'zəmˈiːn', 'zəmˈiːn'), ('ur', 'مزدورں', 'mˌəzdˈuːrən', 'mˌəzdˈuːrən'),      # ن; no nasal ə
    ('ur', 'پھر', 'phˈɪr', 'pʰˈɪr'), ('ur', 'سمتھ', 'sˈɪmthh', 'sˈɪmtʰ'), ('ur', 'بدحال', 'bˌədhˈaːl', 'bˌədhˈaːl'),      # ھ, not ح
    ('ur', 'بچھڑے', 'bˈɪchr.eː', 'bˈɪcʰɽeː'), ('ur', 'صرف', 'ʂˈɪrf', 'sˈɪrf'), ('ur', 'ظلم', 'ʐˈʊlm', 'zˈʊlm'), ('sd', 'صرف', 'ʂˈɪrf', 'ʂˈɪrf'), ('ar', 'ذ', 'ð', 'ð'),
])
def test_urdu_and_sindhi_label_rules(lang, word, ipa, want):
    from training.preprocessing.label_rules import fix_ipa
    assert fix_ipa(word, ipa, lang) == want


def test_token_tables_agree():
    """A token added to one table and forgotten in another."""
    from zerzabar import lang_group_inventory as LGI, phoneme_features as PF, phoneme_inventory_gold as PI
    from zerzabar.ipa import TONE_VOCAB
    assert len(set(PI.TOKENS)) == PI.N_TOKENS == LGI.load()['gold']['n_tokens']
    assert set(PI.PHONEMES) <= set(PF.FEATURES)                       # else its class is 'other'
    assert not set(PI.PHONEMES) & set(PI.BACKOFF)
    assert (PF.N_GROUPS, len(TONE_VOCAB)) == (15, 22)
    for group in LGI.list_all_lang_groups:
        rec = LGI.inventory(group)
        assert rec['tokens'] == [PI.TOKENS[i] for i in rec['gold_index']]
        assert rec['n_tokens'] == len(rec['tokens'])
        unk = rec['tokens'].index(PI.UNK)
        local = {t: i for i, t in enumerate(rec['tokens'])}
        local.setdefault('ɚ', local.get('ɝ', unk))                    # butter: read as the ɝ of bird
        assert rec['gold_to_local'] == [local.get(t, unk) for t in PI.TOKENS]


def test_unstressed_er_is_read_as_the_stressed_one_in_latin():
    from zerzabar import lang_group_inventory as LGI, phoneme_inventory_gold as PI
    er = PI.TOKEN_INDEX['ɚ']
    assert LGI.decode(LGI.to_local([er], 'en')['local_ph'], 'en') == ['ɝ']
    assert LGI.decode(LGI.to_local([er], 'zh')['local_ph'], 'zh') == ['ɚ']
    assert LGI.to_local([er], 'ru')['n_folded'] == 1
    from zerzabar.pins import ipa_to_label
    assert ipa_to_label('ˈbʌtɚ', 'en', 'latin')[0] == ['b', 'ʌ', 't', 'ɝ']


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
    ('ro', 'ro'), ('ron', 'ro'), ('ro-MD', 'ro'), ('ar-EG', 'ar'), ('ara', 'ar'), ('ar-SA', 'ar'), ('iw', 'he'),   # own tag
    ('xx', 'und'), ('tlh', 'und'), ('und', 'und'), ('pa-Arab', 'und'),                          # unknown language
    # a group model has the language (variant or code unknown), Han script, or no language code: not a guess
    ('en-AU', None), ('zh-TW', None), ('cmn-TW', None), ('hr-BA', None), ('ger', None), ('cze', None),
    ('nan', None), ('wuu', None), ('my', None), ('my-MM', None), ('bur', None), ('mya', None), ('english', None), ('', None),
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


def _manifest_dir(tmp_path):
    """A models directory with a manifest but no model files: enough for Languages."""
    from zerzabar.models import MANIFEST, MANIFEST_FORMAT
    (tmp_path / MANIFEST).write_text(json.dumps({
        'format': MANIFEST_FORMAT, 'fallback': None,
        'groups': {'latin': {'default': 'latin/x.pt', 'langs': ['en'], 'finetunes': {}}}}))
    return str(tmp_path)


def test_manifest_without_fallback(tmp_path):
    from zerzabar.models import Registry
    r = Registry(_manifest_dir(tmp_path))              # the v0.1.0 manifest
    assert r.langs == ['en'] and r.fallback is None and r.files() == ['latin/x.pt']


def test_languages_without_models(tmp_path):
    """Languages answers supports() and resolve() from the manifest alone, and imports no torch."""
    import subprocess
    code = ('import sys, zerzabar\n'
            'L = zerzabar.Languages()\n'
            'print(L.supports("en"), L.supports("en-US"), L.supports("xx"), L.resolve("eng"), '
            'L.langs, "torch" in sys.modules)')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         env={**os.environ, 'ZERZABAR_MODELS': _manifest_dir(tmp_path)})
    assert out.stdout.strip() == "True True False en ['en'] False", out.stderr


@needs_models
def test_g2p_is_a_languages(g):
    """G2P keeps every Languages method, on the same instance."""
    from zerzabar.languages import Languages
    assert isinstance(g, Languages)
    assert g.supports('en') and g.resolve('en-US') == 'en' and g.lang_info('en')['lang'] == 'en'


def _hub_spy(monkeypatch, tmp_path, missing=()):
    """Make the Hub the only source and record every download asked for."""
    hub = pytest.importorskip('huggingface_hub')
    from zerzabar.models import MANIFEST
    import zerzabar.models as models
    monkeypatch.setattr(models, 'default_dir', lambda: None)
    calls = []

    def fake(repo, filename, **kw):
        calls.append({'repo': repo, 'file': filename, **kw})
        if filename in missing:
            raise FileNotFoundError(f'{filename} is not cached')
        return _manifest_dir(tmp_path) + '/' + MANIFEST if filename == MANIFEST else str(tmp_path / filename)

    monkeypatch.setattr(hub, 'hf_hub_download', fake)
    return calls


def test_hub_token_and_offline_reach_every_download(monkeypatch, tmp_path):
    from zerzabar.models import Registry
    calls = _hub_spy(monkeypatch, tmp_path)
    r = Registry(hf_token='t0ken', offline=True)
    r.model_for('en')
    assert [c['file'] for c in calls] == ['manifest.json', 'latin/x.pt']   # no config.json: that is a network ping
    assert all(c['token'] == 't0ken' and c['local_files_only'] is True for c in calls)


def test_hub_without_offline_sends_no_local_files_only(monkeypatch, tmp_path):
    from zerzabar.models import Registry
    calls = _hub_spy(monkeypatch, tmp_path)
    Registry()
    assert [c['file'] for c in calls] == ['manifest.json', 'config.json']
    assert all(c['token'] is None and c['local_files_only'] is False for c in calls)


def test_offline_says_what_is_missing(monkeypatch, tmp_path):
    from zerzabar.models import Registry
    _hub_spy(monkeypatch, tmp_path, missing=('manifest.json',))
    with pytest.raises(FileNotFoundError, match='offline=True'):
        Registry(offline=True)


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
    assert out['tonal'] is False
    with open(src, 'w') as f:
        json.dump({'lang': 'zh', 'segments': [{'start': 0, 'end': 1, 'text': '你好'}]}, f)
    out = phonemize_srt(g, src, dst)
    assert out['tonal'] is True and any(out['segments'][0]['tone'])


@needs_models
def test_tonal(g):
    """`tonal` is True for exactly the languages whose dictionary writes the tones of its words."""
    import numpy as np
    for lang in g.langs:
        m = g.model(lang)
        ids = m.lexicon._table(lang)['\0arrays'][1]
        toned = [i for i, t in m.vocab.marker_tone.items() if m.vocab.tone_vocab[t]]
        assert g.lang_info(lang)['tonal'] == (np.isin(ids, toned).sum() >= m.lexicon.size(lang)), lang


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
    """The table, the senses as the teacher of heteronyms_auto is told them, and its classifiers need no model."""
    from heteronym_teacher import described
    from zerzabar.heteronyms import Heteronyms
    from zerzabar.readings import ReadingPicker
    h = Heteronyms()
    assert h.table['en']['record'] == {'noun': 'ɹˈɛkɝd', 'verb': 'ɹɪkˈɔɹd'}
    assert h.readings('en', 'learned')[0] == 'ɫɝnd'
    assert h.readings('fr', 'est') == ['ɛ', 'ɛst'] and h.readings('fr', 'président')[0] == 'pʁezidɑ̃'
    for lang in h.langs():
        for word in h.table[lang]:
            senses = described(h, lang, word)
            assert all(text for _, text in senses), word          # every reading can be put to the teacher
            assert len({text for _, text in senses}) == len(senses), word
    picker = ReadingPicker()
    for lang, words in picker.words.items():
        for word, (first, ipas) in words.items():                 # the classifiers know the readings of the table
            assert sorted(ipas) == sorted(h.readings(lang, word)), word
            assert first + len(ipas) - 1 <= len(picker.bias[picker.meta['uses'][lang]]), word


class _Asked:
    """Stands in for the classifiers of heteronyms_auto: picks the second reading and keeps the questions."""

    def __init__(self, g2p):
        from zerzabar.readings import ReadingPicker
        self.readings, self.knows, self.questions = g2p.heteronyms.readings, ReadingPicker().knows, []

    def pick(self, lang, words, i, norm):
        self.questions.append((list(words), i))
        return self.readings(lang, norm)[1]


@needs_models
def test_heteronyms():
    """Off by default: the usual reading. Auto: the classifiers are asked about the word in its sentence."""
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('he has read', 'en').ipa[2] == 'ɹˈid' and off._picker is None
    own = zerzabar.G2P(heteronyms_auto=True)
    own._picker = model = _Asked(own)
    r = own.phonemize('He has read it', 'en').check()
    assert r.ipa[2] == 'ɹˈɛd' and r.source[2] == 'context'
    assert model.questions == [(['He', 'has', 'read', 'it'], 2)]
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
    own._picker = model = _Asked(own)
    r = own.phonemize('les poules couvent', 'fr').check()
    assert r.ipa[2] == 'kuv' and r.source[2] == 'context'
    assert own.phonemize('c\'est évident', 'fr').ipa[-1] == 'evidɑ̃' and len(model.questions) == 1    # not covered


def test_hindi_spelling():
    """Hindi words in Urdu letters, with the vowels Urdu leaves out as the key (scripts/build_hindi_readings.py)."""
    from build_hindi_readings import fold, parse
    for hindi, urdu, key in [('खिलें', 'کھلیں', '.i.E.'), ('खुलें', 'کھلیں', '.u.E.'), ('चुकी', 'چکی', 'u.I'), ('चक्की', 'چکی', '..I'),
                             ('मौत', 'موت', '.W.'), ('हुए', 'ہوئے', '.U.E'), ('लिए', 'لیے', '.IE'), ('आप', 'آپ', '..'), ('हवा', 'ہوا', '.C.')]:
        assert parse(hindi) == (fold(urdu)[0], key), hindi
    assert parse('उप')[0] != fold('آپ')[0] and parse('बिंदु') is None


def test_shared_readings():
    """The Urdu words whose readings come from Hindi: the table, the classifiers, and none of them in the hand-written table."""
    from zerzabar.heteronyms import Heteronyms
    from zerzabar.readings import ReadingPicker
    h, picker = Heteronyms(), ReadingPicker()
    assert set(h.more) == set(picker.shared) == {'ur'} and h.more['ur'].keys() == picker.shared['ur'].keys()
    assert not h.more['ur'].keys() & h.table['ur'].keys() and 'کھلیں' in h.more['ur']
    for word, readings in picker.shared['ur'].items():
        assert picker.knows('ur', word) and {r[0] for r in readings} <= set(h.readings('ur', word)), word
        assert all(0 <= k < len(picker.shared_weights) for r in readings for k in r[1]), word


@needs_models
def test_hindi_readings_at_run_time():
    """Only heteronyms_auto uses them: manual mode reads and reports these words as before, and a word on its own is not asked."""
    import warnings
    import zerzabar
    off = zerzabar.G2P()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        r = off.phonemize('پھول کھلتے ہیں', 'ur')
    assert r.source[1] != 'context' and not r.heteronyms
    own = zerzabar.G2P(heteronyms_auto=True)
    own._picker = model = _Asked(own)
    r = own.phonemize('پھول کھلتے ہیں', 'ur').check()
    assert r.ipa[1] == own.variants('کھلتے', 'ur')[1] and r.source[1] == 'context'
    assert [(h['word'], h['reading'], h['by']) for h in r.heteronyms] == [('کھلتے', 2, 'context')]
    n = len(model.questions)
    assert own.ipa('کھلتے', 'ur') == off.ipa('کھلتے', 'ur') and len(model.questions) == n
    own.pin('ur', 'کھلتے', 'kʰˈʊlteː')
    assert own.phonemize('پھول کھلتے ہیں', 'ur').ipa[1] == 'kʰˈʊlteː' and len(model.questions) == n


@needs_models
def test_urdu_heteronyms():
    import zerzabar
    off = zerzabar.G2P(heteronyms_warn=False)
    assert off.phonemize('حکومت کا دور', 'ur').ipa[1:] == ['kaː', 'dˈɔːr']
    assert off.ipa('کو', 'ur') == 'kˈoː' and off.ipa('قسم^2', 'ur') == 'qˈʌsəm'
    assert off.ipa('اس', 'ur') == 'ɪs' and off.ipa('اس^2', 'ur') == 'ʊs'       # two readings, not in the table
    for word in off.heteronyms.table['ur']:                  # the default is used only for a lexicon word
        assert off.phonemize(word, 'ur').source == ['lexicon'], word
    assert off.variants('میل', 'ur') == ['mˈeːl', 'mˈiːl', 'mˈɛːl']
    own = zerzabar.G2P(heteronyms_auto=True)
    own._picker = model = _Asked(own)
    r = own.phonemize('خدا کی قسم', 'ur').check()
    assert r.ipa[2] == 'qˈʌsəm' and r.source[2] == 'context'
    assert own.phonemize('یہ کیا ہے', 'ur').ipa[1] == 'kjˈaː' and len(model.questions) == 2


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
    own._picker = model = _Asked(own)
    own.phonemize('他还了书', 'zh')
    assert len(model.questions) == 1
    for text, ipa in (('快乐的乐', 'lɤ˥˩'), ('音乐的乐', 'ɥœ˥˩'), ('银行的行', 'xɑŋ˧˥'), ('行走的行', 'ɕɪŋ˧˥'), ('长大的长', 'd͡ʐɑŋ˨˩˦'),
                      ('重复的重', 'ʈʂʰʊŋ˧˥'), ('子弹的弹', 'dan˥˩'), ('首都的都', 'du˥˥')):       # named by the word before, with or without a model
        assert off.phonemize(text, 'zh').ipa[-1] == own.phonemize(text, 'zh').ipa[-1] == ipa, text
    assert off.phonemize('音樂的樂', 'zh-Hant').ipa[-1] == 'ɥœ˥˩'
    assert off.phonemize('音乐的乐，不是快乐的乐', 'zh').ipa[2] == 'ɥœ˥˩'
    assert off.phonemize('首都的都是外地人', 'zh').ipa[2] == 'doʊ˥˥'
    assert off.phonemize('消费增长的长效机制', 'zh').ipa[-3] == 'ʈʂʰɑŋ˧˥'
    assert len(model.questions) == 1
    own.phonemize('快乐', 'zh')
    assert len(model.questions) == 1                                                  # a dictionary word: nothing to choose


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
    own._picker = model = _Asked(own)
    r = own.phonemize('эти страны', 'ru').check()
    assert r.ipa[1] == 'stranɨ' and r.source[1] == 'context' and len(model.questions) == 1


def test_yo_spelled_as_ye():
    from training.lexicon import spell_yo_as_ye
    words = {'идёт': [[1]], 'всё': [[2]], 'все': [[3]]}
    assert spell_yo_as_ye(words) == 1 and words == {'идёт': [[1]], 'идет': [[1]], 'всё': [[2]], 'все': [[3]]}


def test_heteronym_prompt():
    """What the model of heteronyms_auto reads: the sentence twice, the word found in the second copy."""
    from zerzabar.readings import prompt
    for lang, words, i in (('en', ['We', 'read', '', 'read', 'it'], 3), ('zh', ['我', '还', '了'], 1), ('en', ['a'] * 80 + ['read'], 80)):
        text, start, end = prompt(lang, words, i, 2)
        one = text.split('\n')[0]
        assert text == one + '\n' + one and text[start:end] == words[i] and start > len(one)
    assert prompt('en', ['We', 'read', '', 'read', 'it'], 3, 1) == ('We read read it', 8, 12)
    assert prompt('zh', ['我', '还', '了'], 1, 1) == ('我还了', 1, 2)
    assert prompt('fr', ['je', 'lis'], 1, 2) == prompt('fr', ['Je', 'lis'], 1, 2) == ('Je lis\nJe lis', 10, 13)


@pytest.fixture(scope='module')
def auto():
    """The real model of heteronyms_auto, where transformers is installed and the model is already downloaded."""
    pytest.importorskip('transformers')
    hub = pytest.importorskip('huggingface_hub')
    from zerzabar.readings import ReadingPicker
    for e in ReadingPicker().meta['encoders']:
        if not any(isinstance(hub.try_to_load_from_cache(e['model'], f, revision=e['revision']), str)
                   for f in ('model.safetensors', 'model.safetensors.index.json')):
            pytest.skip(f"{e['model']} is not downloaded")
    import zerzabar
    return zerzabar.G2P(heteronyms_auto=True)


@needs_models
@pytest.mark.parametrize('lang, text, word, ipa', [
    ('en', 'We stayed inside and read books all afternoon', 'read', 'ɹˈɛd'), ('en', 'I like to read books', 'read', 'ɹˈid'),
    ('en', 'The wire is made of lead', 'lead', 'ɫˈɛd'), ('en', 'They record the show every week', 'record', 'ɹɪkˈɔɹd'),
    ('en', 'The painting is full of minute brushstrokes', 'minute', 'maɪnˈut'), ('en', 'Wait a minute please', 'minute', 'mˈɪnət'),
    ('en', 'The sow lay on her side to nurse', 'sow', 'sˈaʊ'), ('ur', 'جوتے اتار کر پیر دھو لو', 'پیر', 'pˈɛːr'),
    ('fr', 'Les poules couvent leurs œufs', 'couvent', 'kuv'), ('ur', 'خدا کی قسم میں سچ بول رہا ہوں', 'قسم', 'qˈʌsəm'),
    ('ur', 'یہ معاہدہ ایک اہم سنگ میل ہے', 'میل', 'mˈiːl'), ('ur', 'ڈاکٹر نے کان کا میل صاف کیا', 'میل', 'mˈɛːl'),
    ('ur', 'انہوں نے نئے منصوبے کا اعلان کیا', 'کیا', 'kɪjˈaː'), ('ur', 'آپ کا نام کیا ہے', 'کیا', 'kjˈaː'),
    ('fr', 'il n\'y en a plus', 'plus', 'ply'), ('fr', 'Tu dois manger plus', 'plus', 'plys'),
    ('fr', 'Nous portions les valises', 'portions', 'pɔʁtjɔ̃'), ('fr', 'Un bouquet de lis blancs', 'lis', 'lis'),
    ('ru', 'Он отошёл от окна', 'окна', 'ɐkna'), ('ru', 'Закрой окна на ночь', 'окна', 'oknə'), ('ru', 'Я мою посуду', 'мою', 'mojʊ'),
    ('zh', '国王决定迁都到南方', '都', 'du˥˥'), ('zh', '孩子们都睡了', '都', 'doʊ˥˥'), ('zh', '他整天乐呵呵的', '乐', 'lɤ˥˩'), ('zh-Hant', '農民在地裡種菜', '地', 'di˥˩'),
    ('ru', 'Он повесил на дверь замок', 'замок', 'zɐmok'), ('zh', '我借的书已经还了', '还', 'xwan˧˥'),
])
def test_heteronyms_auto(auto, lang, text, word, ipa):
    r = auto.phonemize(text, lang).check()
    i = r.words.index(word)
    assert r.ipa[i] == ipa
    assert [h['by'] for h in r.heteronyms if h['word_num'] == i] == ['context']


@needs_models
def test_words_written_in_pieces(g):
    """ملا قات is ملاقات, not the heteronym ملا; only spaces may be between the pieces, and a list of words is kept as given."""
    assert g.split('وزیر سے ملا قات کی', 'ur') == ['وزیر', 'سے', 'ملاقات', 'کی']
    assert g.split('ملا ز مین', 'ur') == ['ملازمین'] and g.split('بنا ئے گئے', 'ur') == ['بنائے', 'گئے']
    r = g.phonemize('وزیر سے ملا قات کی', 'ur').check()
    assert r.ipa[2] == g.ipa('ملاقات', 'ur') and not r.heteronyms
    assert g.split('مشرف کا دور، ان کے', 'ur') == ['مشرف', 'کا', 'دور', 'ان', 'کے']
    assert g.split('وہ مجھے ملا', 'ur') == ['وہ', 'مجھے', 'ملا'] and g.split('ہاتھ یا سر', 'ur') == ['ہاتھ', 'یا', 'سر']
    assert g.phonemize_words(['ملا', 'قات'], 'ur').words == ['ملا', 'قات']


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
