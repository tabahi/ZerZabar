"""Where the model files are, and which one reads each language.

A models directory holds one folder per language group, each with that group's
model files (`<group>/<name>.pt`, written by training/train.py), and a manifest:

    {"format": "zerzabar-manifest/1",
     "groups": {"latin": {"default": "latin/v001_latin_k.pt",
                          "langs": ["af", "ang", ..., "uz"],
                          "finetunes": {"en": "latin/v001_latin_g.pt"}}, ...},
     "fallback": {"model": "fallback/v001_fallback_all_c.pt", "langs": ["aa", ..., "zza"]}}

A group's default model reads all of its languages. A fine-tune, trained on some
of them only (its file's extra['langs']), reads those instead. `fallback` (null if
there is none) is the model of all languages: it reads `langs`, which no group model
has, with their own tag, and any other language as 'und' (G2P.resolve). A model file
is a fallback if its vocabulary has the language 'und'.

Without a manifest.json the directory is scanned (the model files' metadata only:
torch.load with mmap, so no weights are read). Folders inside a group folder
(crap/, old runs) are not looked at. Write the manifest with

    python -m zerzabar.models DIR            # print it
    python -m zerzabar.models DIR --write    # DIR/manifest.json

The directory is, in order: the `models_dir` argument, $ZERZABAR_MODELS, and in a
source checkout its tmp/checkpoints/. With none of these, the models come from the
Hugging Face Hub repo Tabahi/ZerZabar (pip install ZerZabar[hub]): its manifest.json
first, then each model file the first time a language needs it, into the Hub cache
($HF_HOME). `revision` pins a release tag; $ZERZABAR_REVISION sets it too.

`hf_token` is a Hub read token, for the rate limit the Hub gives unauthenticated
callers (whose warning it also silences); $HF_TOKEN does the same. `offline` True
takes every Hub file from the cache only, never the network, and raises
FileNotFoundError for one that is not there. A models directory needs neither.
"""
import json
import os

from .lang_codes import DROPPED_ISO, UND, normalize_iso

MANIFEST = 'manifest.json'
MANIFEST_FORMAT = 'zerzabar-manifest/1'
ENV = 'ZERZABAR_MODELS'
HUB_REPO = 'Tabahi/ZerZabar'
ENV_REVISION = 'ZERZABAR_REVISION'

_SOURCE_CHECKOUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'tmp', 'checkpoints')


def default_dir():
    """The models directory to use when none is given, or None."""
    if os.environ.get(ENV):
        return os.environ[ENV]
    if os.path.isdir(_SOURCE_CHECKOUT):
        return _SOURCE_CHECKOUT
    return None


def read_meta(path):
    """A model file -> {'group', 'langs' (the vocabulary's), 'trained_langs' (a
    fine-tune's, else None), 'name'} without reading its weights."""
    import torch
    try:
        b = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    except RuntimeError:                      # not a zip-format file: read it whole
        b = torch.load(path, map_location='cpu', weights_only=False)
    extra = b.get('extra') or {}
    return {'group': b['vocab']['lang_group'], 'langs': sorted(b['vocab']['langs']),
            'trained_langs': extra.get('langs') or None,
            'name': extra.get('name') or os.path.splitext(os.path.basename(path))[0]}


def scan(models_dir):
    """Build the manifest of a models directory from its files."""
    groups, fallback = {}, None
    for group in sorted(os.listdir(models_dir)):
        gdir = os.path.join(models_dir, group)
        if not os.path.isdir(gdir):
            continue
        for f in sorted(os.listdir(gdir)):
            if not f.endswith('.pt') or not os.path.isfile(os.path.join(gdir, f)):
                continue
            rel = f'{group}/{f}'
            meta = read_meta(os.path.join(gdir, f))
            if UND in meta['langs']:
                if fallback:
                    raise ValueError(f'{models_dir}: two fallback models: {fallback["model"]} and {rel} '
                                     f'(move one out, e.g. into {group}/crap/)')
                fallback = {'model': rel, 'langs': meta['langs']}
                continue
            g = groups.setdefault(meta['group'], {'default': None, 'langs': [], 'finetunes': {}})
            if meta['trained_langs']:
                for lang in meta['trained_langs']:
                    if lang in g['finetunes']:
                        raise ValueError(f'{models_dir}: two fine-tunes for {lang}: '
                                         f'{g["finetunes"][lang]} and {rel}')
                    g['finetunes'][lang] = rel
            else:
                if g['default']:
                    raise ValueError(f'{models_dir}: two default models for {meta["group"]}: '
                                     f'{g["default"]} and {rel} (move one out, e.g. into {group}/crap/)')
                g['default'] = rel
                g['langs'] = meta['langs']
    for name, g in groups.items():
        if not g['default']:
            raise ValueError(f'{models_dir}: group {name} has fine-tunes but no default model')
    if fallback:
        covered = {UND}.union(*(g['langs'] for g in groups.values()))
        fallback['langs'] = [l for l in fallback['langs'] if l not in covered]
    return {'format': MANIFEST_FORMAT, 'groups': groups, 'fallback': fallback}


def load_manifest(models_dir):
    path = os.path.join(models_dir, MANIFEST)
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            m = json.load(f)
        if m.get('format') != MANIFEST_FORMAT:
            raise ValueError(f'{path}: not a {MANIFEST_FORMAT} file')
        return m
    return scan(models_dir)


def _hub_download(repo, filename, revision, token=None, offline=False):
    """A file of the Hub repo -> its path in the cache. `offline`: take it from the cache
    only, never the network; `token`: a Hub read token (else $HF_TOKEN, else none)."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise FileNotFoundError(
            f'no models directory (pass models_dir or set ${ENV}), and huggingface_hub is not installed '
            f'to download them from {repo}: pip install ZerZabar[hub]') from None
    try:
        return hf_hub_download(repo, filename, revision=revision, token=token, local_files_only=offline)
    except Exception as e:
        if not offline:
            raise
        raise FileNotFoundError(
            f'offline=True and {repo}/{filename} is not in the Hub cache ($HF_HOME): download it once '
            f'online, or pass models_dir (${ENV}) with a local copy of the models') from e


class Registry:
    """lang -> model file, for a models directory or the Hub repo."""

    def __init__(self, models_dir=None, repo=HUB_REPO, revision=None, offline=False, hf_token=None):
        models_dir = models_dir or default_dir()
        self.repo = self.revision = None
        self.offline, self.hf_token = bool(offline), hf_token
        if models_dir:
            if not os.path.isdir(models_dir):
                raise FileNotFoundError(f'{models_dir}: no such models directory')
            self.dir = models_dir
            self.manifest = load_manifest(models_dir)
        else:                                  # the Hub: the manifest now, model files on demand
            self.repo, self.revision = repo, revision or os.environ.get(ENV_REVISION) or None
            path = self._download(MANIFEST)
            self.dir = os.path.dirname(path)
            with open(path, encoding='utf-8') as f:
                self.manifest = json.load(f)
            if self.manifest.get('format') != MANIFEST_FORMAT:
                raise ValueError(f'{repo}/{MANIFEST}: not a {MANIFEST_FORMAT} file')
            if not self.offline:
                try:                           # nothing is read from it: the Hub counts downloads by this file
                    self._download('config.json')
                except Exception:              # releases up to v0.1.1 don't have it
                    pass
        self.by_lang = {}                      # lang -> (group, relative file)
        for group, g in self.manifest['groups'].items():
            for lang in g['langs']:
                self.by_lang[lang] = (group, g['finetunes'].get(lang, g['default']))
        self.fallback = self.manifest.get('fallback')
        if self.fallback:
            for lang in [*self.fallback['langs'], UND]:
                if normalize_iso(lang) not in DROPPED_ISO:
                    self.by_lang.setdefault(lang, ('fallback', self.fallback['model']))

    def _download(self, filename):
        return _hub_download(self.repo, filename, self.revision, self.hf_token, self.offline)

    @property
    def langs(self):
        return sorted(l for l in self.by_lang if l != UND)

    def model_for(self, lang):
        """lang (a code the registry knows) -> (group, absolute path)."""
        group, rel = self.by_lang[lang]
        if self.repo:
            return group, self._download(rel)
        return group, os.path.join(self.dir, rel)

    def files(self):
        out = []
        for g in self.manifest['groups'].values():
            out.append(g['default'])
            out.extend(sorted(set(g['finetunes'].values())))
        if self.fallback:
            out.append(self.fallback['model'])
        return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description='the manifest of a models directory')
    ap.add_argument('dir', nargs='?', default=None)
    ap.add_argument('--write', action='store_true', help=f'write DIR/{MANIFEST}')
    a = ap.parse_args()
    d = a.dir or default_dir()
    m = scan(d)
    text = json.dumps(m, ensure_ascii=False, indent=1)
    if a.write:
        with open(os.path.join(d, MANIFEST), 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print('wrote', os.path.join(d, MANIFEST))
    else:
        print(text)


if __name__ == '__main__':
    main()
