"""G2P task: turn transcript SRTs into phoneme-layer JSON.

"""

import os
import sys
import json
import traceback

from tqdm import tqdm


def _resolve(path, metadata_dir):
    """paths_list stores paths as absolute, or '$/...' relative to METADATA_DIR."""
    if not path:
        return path
    if path[:2] == '$/':
        return os.path.join(metadata_dir, path[2:])
    if path[0] != '/' and metadata_dir:
        return os.path.join(metadata_dir, path)
    return path


def task_g2p_phonemize(paths_list, device='cpu', redo=False, metadata_dir='', batch_size=256,
                       output_ext='.gs.json', skip_unsupported=True, models_dir=None):
    """Phonemize every transcribed clip in `paths_list` (zerzabar.srt.phonemize_srt).

    Each clip's 'lang' is a single BCP 47 code ('en', 'pt-BR', 'zh-Hant').

    skip_unsupported  skip languages with no model, or that need word segmentation
                      but have no segmenter, rather than stopping the run.
    """
    import zerzabar
    from zerzabar import word_segmentation as WS
    from zerzabar.srt import phonemize_srt

    G = zerzabar.G2P(models_dir=models_dir, device=device, batch_size=batch_size)
    print('G2P: %s' % G)

    done = skipped = failed = 0
    langs = []
    for lang in sorted({clip['lang'] for clip in paths_list}):
        try:
            G.resolve(lang)
            if not G.supports(lang):         # only a rough guess ('und'): not good enough for labels
                raise zerzabar.UnsupportedLanguageError('no model was trained on %s' % lang)
        except zerzabar.UnsupportedLanguageError as ex:
            if not skip_unsupported:
                raise
            print('G2P: skipping %s -- %s' % (lang, ex))
            continue
        if not WS.has_segmenter(lang):
            if not skip_unsupported:
                raise zerzabar.UnsupportedLanguageError('%s needs word segmentation and has no segmenter' % lang)
            print('G2P: skipping %s: needs word segmentation and has no segmenter' % lang)
            continue
        if LC_needs(lang):
            WS.require_segmenter(lang)       # a missing package stops the run here, by name
        langs.append(lang)
    print('G2P: languages:', langs)

    for lang in langs:
        clips = [p for p in paths_list if p.get('lang') == lang]
        for i in tqdm(range(len(clips)), leave=False, desc='G2P phonemizing %s' % lang):
            clip = clips[i]
            srt_path = _resolve(clip.get('srt'), metadata_dir)
            if not srt_path:
                print('Error: clip %d has no srt path' % i, clip.get('srt'))
                failed += 1
                continue
            gs_out_path = srt_path.replace('.srt.json', output_ext).replace('.srt', output_ext)
            if os.path.exists(gs_out_path) and not redo:
                skipped += 1
                continue
            if not os.path.exists(srt_path):
                print('Error: srt not found', srt_path)
                failed += 1
                continue
            try:
                phonemize_srt(G, srt_path, gs_out_path, lang=lang)
                done += 1
            except zerzabar.UnsupportedLanguageError:
                raise                       # a data or config bug, not a per-clip fluke
            except Exception:
                failed += 1
                print('Error phonemizing', srt_path)
                traceback.print_exc()

    print('Done. written=%d skipped=%d failed=%d from total clips %d' % (done, skipped, failed, len(paths_list)))
    print('G2P stats:', dict(G.stats))
    return G


def LC_needs(lang):
    from zerzabar import lang_codes as LC
    return LC.needs_word_segmentation(lang)


def check_sample(device='cpu'):
    """Round-trip a synthetic SRT so the format can be eyeballed."""
    import tempfile
    import zerzabar
    from zerzabar.srt import phonemize_srt

    srt = {
        'lang': 'en-US',
        'audio_path': 'tmp/data/audio_samples/test1.wav',
        'segments': [{
            'start': 0.0, 'end': 1.4, 'text': 'hello world',
            'words': [{'word': 'hello', 'start': 0.0, 'end': 0.6, 'probability': 0.9},
                      {'word': 'world', 'start': 0.7, 'end': 1.4, 'probability': 0.9}],
            'trim': [0.3, 0.1],
        }],
    }
    d = tempfile.mkdtemp()
    srt_path, gs_out_path = os.path.join(d, 'x.srt'), os.path.join(d, 'x.gs.json')
    with open(srt_path, 'w') as f:
        json.dump(srt, f)
    G = zerzabar.G2P(device=device)
    phonemize_srt(G, srt_path, gs_out_path)
    with open(gs_out_path) as f:
        print(json.dumps(json.load(f), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    check_sample('cpu')
