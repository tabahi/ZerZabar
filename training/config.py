"""Training configuration: one YAML file per run, training/cfg/v<rev>_<lang_group>_<variant>.yml.

The run's name is the file name (v001_abjad_a): v001 is the model revision,
_a a variant of its settings. The name must contain the config's lang_group.
"""
import os
import re

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(REPO, 'tmp', 'runs')
SECTIONS = ('data', 'model', 'loss', 'optim', 'trainer', 'wandb')
NAME_RE = re.compile(r'v(\d{3})_([a-z_]+)_([a-z0-9]+)')


class Config(dict):
    """A dict with attribute access (cfg.model.d_model), nested."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k)
        return Config(v) if isinstance(v, dict) else v


def load(path):
    with open(path, encoding='utf-8') as f:
        d = yaml.safe_load(f)
    name = os.path.splitext(os.path.basename(path))[0]
    m = NAME_RE.fullmatch(name)
    if not m:
        raise ValueError(f'{path}: name must be v<3 digits>_<lang_group>_<variant>, e.g. v001_abjad_a')
    if m.group(2) != d.get('lang_group'):
        raise ValueError(f'{path}: name says {m.group(2)!r}, lang_group is {d.get("lang_group")!r}')
    missing = [s for s in SECTIONS if s not in d]
    if missing:
        raise ValueError(f'{path}: missing sections {missing}')
    d['name'] = name
    d['revision'] = 'v' + m.group(1)
    d['run_dir'] = os.path.join(RUNS, name)
    ck = d.get('checkpoint_dir') or os.path.join('tmp', 'checkpoints', d['lang_group'])
    d['checkpoint_dir'] = ck if os.path.isabs(ck) else os.path.join(REPO, ck)
    init = d.get('init_from')
    d['init_from'] = (init if os.path.isabs(init) else os.path.join(REPO, init)) if init else None
    d['cfg_path'] = os.path.abspath(path)
    return Config(d)
