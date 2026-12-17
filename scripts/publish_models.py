"""Stage the ZerZabar models for the Hugging Face Hub repo Tabahi/ZerZabar, and upload them.

    python scripts/publish_models.py                       # stage into tmp/hub_stage/, upload nothing
    python scripts/publish_models.py --upload --tag v0.1.0 # upload the staged folder, tag the revision

The staged folder is what zerzabar.models reads from the Hub:

    manifest.json              which model reads each language (zerzabar.models.scan)
    config.json                fetched by zerzabar with the manifest; the Hub counts downloads by it
    <group>/<model>.pt         the model files of the manifest (weights, vocabulary, lexicon)
    README.md                  the model card: languages, license of the code and of the data
    DICT_LICENSES.tsv          the source and license of every dictionary in the lexicons
    NOTICE.md
    licenses/                  LGPLLR text and the record of changes to PersPred data (NOTICE.md)

Model files are hard-linked (copied across file systems), so staging is cheap.
Uploading needs `huggingface-cli login` (or $HF_TOKEN) with write access to the repo.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zerzabar import __version__                          # noqa: E402
from zerzabar.models import HUB_REPO, MANIFEST, default_dir, scan   # noqa: E402

CONFIG = {'model_type': 'zerzabar', 'library_name': 'zerzabar', 'manifest': MANIFEST}

CARD = """---
license: gpl-3.0
library_name: zerzabar
tags: [g2p, grapheme-to-phoneme, phonemizer, ipa]
---

# ZerZabar models

Grapheme-to-phoneme models for [ZerZabar](https://github.com/tabahi/zerzabar) (`pip install ZerZabar`):
one small character Transformer per language group and one for the languages of no group, {n_langs} languages in all. Each model file also carries its
group's pronunciation lexicon, which is looked up before the network.

```python
import zerzabar
g = zerzabar.G2P()                 # downloads manifest.json, then each model on first use

r = g.phonemize('The NHS said no.', 'en')
r.words      # ['The', 'NHS', 'said', 'no']
r.ipa        # ['ðə', 'ˈɛnˈeɪtʃˈɛs', 'sˈɛd', 'nˈoʊ']
r.source     # ['lexicon', 'spelled', 'lexicon', 'lexicon']
r.phonemes   # ['ð', 'ə', 'ɛ', 'n', 'e', 'ɪ', 't', 'ʃ', 'ɛ', 's', 's', 'ɛ', 'd', 'n', 'o', 'ʊ']
r.stress     # [0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]
r.word_num   # [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3]

g.ipa('Wörterbuch', 'de')                    # 'vˈœʁtɐbˌuːx'
g.phonemize('Bonjour tout le monde', 'fr').ipa  # ['bɔ̃ʒuʁ', 'tu', 'lə', 'mɔ̃d']
g.phonemize('我们去学校', 'zh').ipa             # ['uɔ˨˩˦mən˧', 'tɕʰy˥˩', 'ɕɥœ˧˥ɕjɑʊ˥˩']  (split into words)
g.phonemize('xin chào', 'vi').ipa             # ['sin˧˧', 'caw˧˨']
g.phonemize('สวัสดีครับ', 'th').ipa             # ['sa˧wa˨˩t̚diː˧', 'kʰrap̚˦˥']
```

Weights are stored as float16 and run as float32.

| group | model | languages |
|---|---|---|
{rows}

## License

The code and the model weights are GPL-3.0. The lexicons inside the model files keep the license of their
sources, listed per dictionary in `DICT_LICENSES.tsv` (see also `NOTICE.md`). Sources with a non-commercial or
no-redistribution license are not used. GPL-only training data (KaamelDict, Persian) was used for training and is
left out of the lexicons.
"""


def stage(models_dir, out):
    m = scan(models_dir)
    os.makedirs(out, exist_ok=True)
    rows = []

    def put(rel):
        src, dst = os.path.join(models_dir, rel), os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    for group, g in sorted(m['groups'].items()):
        for rel in [g['default']] + sorted(set(g['finetunes'].values())):
            put(rel)
        ft = ''.join(f'; {lang}: `{rel}`' for lang, rel in sorted(g['finetunes'].items()))
        rows.append(f'| {group} | `{g["default"]}`{ft} | {" ".join(g["langs"])} |')
    fb = m['fallback']
    if fb:
        put(fb['model'])
        rows.append(f'| fallback | `{fb["model"]}` | {" ".join(fb["langs"])}; any other language approximately |')
    with open(os.path.join(out, MANIFEST), 'w', encoding='utf-8') as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
        f.write('\n')
    with open(os.path.join(out, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(CONFIG, f, indent=1)
        f.write('\n')
    n_langs = len({l for g in m['groups'].values() for l in g['langs']} | set(fb['langs'] if fb else ()))
    with open(os.path.join(out, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(CARD.format(n_langs=n_langs, rows='\n'.join(rows)))
    os.makedirs(os.path.join(out, 'licenses'), exist_ok=True)
    for name, src in (('DICT_LICENSES.tsv', 'sources/DICT_LICENSES.tsv'), ('NOTICE.md', 'NOTICE.md'),
                      ('licenses/LGPLLR.txt', 'licenses/LGPLLR.txt'),
                      ('licenses/PersPred-CHANGES.json', 'licenses/PersPred-CHANGES.json')):
        shutil.copy2(os.path.join(ROOT, src), os.path.join(out, name))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    print(f'staged {out}: {len(rows)} groups, {n_langs} languages, {size / 2**20:.0f} MB')


def upload(out, repo, tag):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type='model', exist_ok=True)
    info = api.upload_folder(repo_id=repo, folder_path=out, repo_type='model',
                             commit_message=f'ZerZabar models {tag or __version__}')
    print('uploaded', info)
    if tag:
        api.create_tag(repo, tag=tag, repo_type='model')
        print('tagged', tag)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--models', default=default_dir())
    ap.add_argument('--out', default=os.path.join(ROOT, 'tmp', 'hub_stage'))
    ap.add_argument('--repo', default=HUB_REPO)
    ap.add_argument('--upload', action='store_true')
    ap.add_argument('--tag', default=None, help='tag the uploaded revision (e.g. v0.1.0)')
    a = ap.parse_args()
    stage(a.models, a.out)
    if a.upload:
        upload(a.out, a.repo, a.tag)


if __name__ == '__main__':
    main()
