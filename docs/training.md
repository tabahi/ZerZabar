# Training

How the models are built, and how to retrain one. You don't need any of this to use ZerZabar.

## Get the data

The dictionaries and raw sources are over 600 MB unpacked, so they are in the repo as a compressed archive
(`training_data.tar.xz.*`, 85 MB). Unpack it once after cloning, it takes a few seconds:

```sh
python scripts/training_data.py unpack
```

If you change anything in `data/` or `sources/`, run `python scripts/training_data.py pack` before committing:
git ignores those folders and only sees the archive.

## What is where

| path | what |
|---|---|
| `data/` | the train / dev / test split of the pronunciation dictionaries: what training reads |
| `sources/` | raw sources, provenance, `DICT_LICENSES.tsv`, and in `base_dicts/` the unsplit dictionaries (from CharsiuG2P, pruned for licensing) |
| `training/preprocessing/` | dictionaries → labelled training data |
| `training/data/` | vocabulary, dataset and batching |
| `training/train.py` | training entry point (PyTorch Lightning) |
| `training/cfg/` | one YAML per shipped model |
| `training/eval/` | evaluation and baselines |
| `training/docs/` | [generated report of each group's data](../training/docs/README.md), per language |
| `tmp/` | everything produced: preprocessed data, checkpoints, run reports (not in git) |

Training needs more than the package does: Lightning, and wandb unless you set `wandb.mode: disabled` in the config.
Run all commands from the repository root.

## Train a group model

For a [language group](lang-groups.md) `G`, for example `cyrillic`:

```sh
# 1. dictionaries -> labelled words in tmp/preprocessed/G/
python training/preprocessing/prepare_dicts.py --lang-group G

# 2. input and output vocabulary
python -m training.data.vocab --lang-group G

# 3. encode, cache and check the dataset
python -m training.data.dataset --lang-group G

# 4. train (--smoke for a 200-step test run, --resume to continue)
python -m training.train training/cfg/<config>.yml

# 5. check which model now reads which language
python -m zerzabar.models
```

Training writes `<checkpoint_dir>/<name>.pt`, a complete model file with its dictionary attached, and test reports in
`tmp/runs/<name>/`. A 15M model takes well under an hour on one modern GPU.

`--min-char-count` in step 2 sets how often a character must occur to get its own id (default 25). Use 1 for scripts
with large character sets (Han, Hangul, Ethiopic) and 2 for small dictionaries.

## Labels

Every source goes through the same pipeline: IPA string → phonemes with stress, length and tone split off
(`zerzabar.ipa.decompose_ipa`) → [gold tokens](gold-inventory.md) → the group's tokens. The token inventories are
fixed; retraining a model does not change them.

Besides the split in `data/`, preprocessing can add:

- **Extra dictionaries** for a language (`EXTRA_SOURCES` in `prepare_dicts.py`), for training only. A source marked
  `ship: False` is also kept out of the dictionary inside the model file.
- **eSpeak NG output** over word lists, for languages where eSpeak NG agrees closely with our dictionaries
  (`scripts/build_espeak.sh`, `fetch_leipzig.py`, `espeak_generate.py`).
- **Hand-written readings** for words the sources get wrong, mostly one-letter words (`sources/own_readings.tsv`).

> **abjad:** the Arabic model was also trained on a private dictionary that is not distributed with this repository.
> Preprocessing expects it at `tmp/private/`; to prepare the group without it, remove the `'ar'` entry from
> `EXTRA_SOURCES`, and `lang_share` / `shipped_share` from the config.

## Configs

A config sets the data mix, model size, optimizer and schedule; the shipped ones are commented. Options used often:

| option | what |
|---|---|
| `init_from` | start from the weights of another run or model file |
| `data.langs` | train on these languages only. The result is a fine-tune, and is used only for them |
| `data.alpha` | how much large languages dominate: a language's weight is rows ^ alpha |
| `data.lang_share` | fix a language's share of all training draws, e.g. `{ar: 0.10}` |
| `data.shipped_share` | fix the share of a language's draws that come from its own dictionary rather than training-only sources |
| `key_langs` | the languages that decide which checkpoint is best |

## Fine-tune one language

Useful where a language lags behind its group. English, Russian and Arabic ship this way; `v001_abjad_p.yml` is a
short example. In short: `init_from` the group model, `data.langs: [xx]`, a lower learning rate and a few thousand steps.

A group folder holds one default model plus any number of fine-tunes. Move a replaced model into a subfolder
(subfolders are ignored), otherwise `zerzabar.models` will see two defaults.

## The fallback model

The fallback is trained on the preprocessed data of the groups plus WikiPron for the languages that have no group:

```sh
python training/preprocessing/prepare_fallback.py --all   # without --all, 15 languages are held out for evaluation
python -m training.data.vocab --lang-group fallback_all --min-char-count 2
python -m training.data.dataset --lang-group fallback_all
python -m training.train training/cfg/v001_fallback_all_c.yml
```

Prepare the groups first. Arabic is taken from WikiPron here, not from the abjad data.

## Evaluate

Training evaluates on the test split at the end. Scores are for the network alone: every test word is in the shipped
dictionary, so with lookup on they would all be right.

```sh
python scripts/accuracy_table.py      # rebuild docs/ACCURACY.md from the reports of the shipped models
```

## Release

```sh
python scripts/publish_models.py --out <new empty dir>            # stage and inspect
python scripts/publish_models.py --out <new empty dir> --upload   # upload to the Hub
```

Use a new directory each time: the script does not empty it, and would upload whatever is left in it.
