"""Transcript files (Whisper / stable-ts JSON) -> phoneme-layer JSON, one segment at a time.

    import zerzabar
    from zerzabar.srt import phonemize_srt
    g = zerzabar.G2P()
    phonemize_srt(g, 'clip.srt.json', 'clip.gs.json', lang='en')

Input (`words` and `trim` optional):
    {"segments": [{"start", "end", "text",
                   "words": [{"word", "start", "end", "probability"}],
                   "trim": [leading_silence, trailing_silence]}],
     "lang": "en", "audio_path": "..."}

Output: the language facts of zerzabar.Result once, and per segment its words and
the parallel phoneme layers:
    {"audio_path", "lang", "group", "model", "tonal", "needs_word_segmentation",
     "word_segmenter", "n_tones", "n_stresses", "n_lengths", "n_gold_ph", "n_gold_phg",
     "segments": [{"start", "end", "text",
                   "words", "ipa", "source",                       # per word
                   "phonemes", "tone", "stress", "length", "word_num",   # per phoneme
                   "gold_ph", "gold_phg", "gold_ph_count", "gold_unmapped"}]}

A segment whose clip starts or ends with silence longer than the thresholds
(MSWC-style `trim`) gets a SIL phoneme there, so a model does not learn to map
silence onto the phoneme at the edge.
"""
import json
import os

from . import lang_codes as LC
from . import phoneme_features as PF
from . import phoneme_inventory_gold as PI

TRIM_START_THRESHOLD = 0.25
TRIM_END_THRESHOLD = 0.30

LANG_KEYS = ('lang', 'group', 'model', 'tonal', 'needs_word_segmentation', 'word_segmenter',
             'n_tones', 'n_stresses', 'n_lengths', 'n_gold_ph', 'n_gold_phg', 'approximate')
SEGMENT_KEYS = ('words', 'ipa', 'source', 'phonemes', 'tone', 'stress', 'length', 'word_num',
                'gold_ph', 'gold_phg', 'gold_ph_count', 'gold_unmapped')


def lang_of_file(srt):
    """The language a transcript file names: 'lang', else the older 'lang_iso' /
    'language' fields, which may hold a BCP 47 code or (files from before
    zerzabar) a CharsiuG2P tag such as 'eng-us'. None if there is none."""
    for k in ('lang', 'lang_iso', 'language'):
        v = (srt.get(k) or '').strip()
        if not v:
            continue
        if v in LC.TAG_TO_ISO:
            return LC.tag_to_bcp47(v)
        return v
    return None


def segment_words(g2p, seg, lang):
    """A transcript segment -> the words to phonemize."""
    words = seg.get('words')
    if words and not LC.needs_word_segmentation(lang):
        # The word list segments better than the raw text (Whisper resolved punctuation).
        return [p for w in words for p in g2p.split(w.get('word', ''), lang)]
    if words:
        # Whisper's words in an unspaced script are tokenizer pieces; rebuild the text.
        return g2p.split(''.join(w.get('word', '') for w in words), lang)
    return g2p.split(seg.get('text', ''), lang)


def add_silence(d, start, end):
    """Put SIL at the start and/or end of a segment dict's layers."""
    sil, sil_ph, sil_phg = PI.SIL, PI.TOKEN_INDEX[PI.SIL], PF.GROUPS.get(PI.SIL, 0)
    for at_start, on in ((True, start), (False, end)):
        if not on or not d['phonemes']:
            continue
        i = 0 if at_start else len(d['phonemes'])
        gi = 0 if at_start else len(d['gold_ph'])
        d['phonemes'].insert(i, sil)
        d['tone'].insert(i, 0)
        d['stress'].insert(i, 0)
        d['length'].insert(i, 0)
        d['word_num'].insert(i, d['word_num'][0 if at_start else -1])
        d['gold_ph_count'].insert(i, 1)
        d['gold_ph'].insert(gi, sil_ph)
        d['gold_phg'].insert(gi, sil_phg)


def phonemize_srt(g2p, srt_path, out_path, lang=None, sil_from_trim=True, audio_path=None,
                  dictionary=True, rules=True, pins=True):
    """Read a transcript JSON and write the phoneme JSON. `lang` (BCP 47) overrides the
    file's own. Returns the output dict."""
    with open(srt_path, encoding='utf-8') as f:
        srt = json.load(f)
    lang = g2p.resolve(lang or lang_of_file(srt) or '')
    head = g2p.phonemize_words([], lang).to_dict()
    out = {'audio_path': audio_path or srt.get('audio_path', ''), **{k: head[k] for k in LANG_KEYS},
           'segments': []}
    for seg in srt.get('segments', []):
        r = g2p.phonemize_words(segment_words(g2p, seg, lang), lang, dictionary, rules, pins).check()
        d = r.to_dict()
        trim = seg.get('trim')
        if sil_from_trim and trim:
            add_silence(d, trim[0] > TRIM_START_THRESHOLD,
                        len(trim) > 1 and trim[1] > TRIM_END_THRESHOLD)
        n = len(d['phonemes'])
        if any(len(d[k]) != n for k in ('tone', 'stress', 'length', 'word_num', 'gold_ph_count')) \
                or sum(d['gold_ph_count']) != len(d['gold_ph']):
            raise ValueError(f'layer misalignment in {srt_path}')
        out['segments'].append({'start': seg.get('start'), 'end': seg.get('end'),
                                'text': seg.get('text', ''), **{k: d[k] for k in SEGMENT_KEYS}})
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    g2p.stats['files'] += 1
    return out
