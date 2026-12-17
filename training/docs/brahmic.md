# Training data: `brahmic`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **4 languages**, local inventory of 96 tokens (gold fingerprint `9438371ed6dd`), 92 of them used.
- **Training:** 17,313 dictionary words (19,028 rows, one per pronunciation variant) and 0 eSpeak NG words (0 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 1,912, dev 198, test 1,977 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `5b6cc0eeb73d`): input 178 ids (170 characters, 4 language tags, 2 source tags, `<pad>` `<unk>`); output 99 ids.
- **Files:** `tmp/preprocessed/brahmic/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| hi | hin (Wiktionary) | CC BY-SA 4.0 | 7,239 | – | 804 | 48 | 495 | 30.0 | dict | 84.4 / 84.4 |
| or | ori (ipa-dict or) | CC BY-SA | 5,099 | – | 566 | 50 | 500 | 26.3 | dict | 99.0 / 99.0 |
| sa | san (Wiktionary) | CC BY-SA 4.0 | 3,323 | – | 369 | 50 | 483 | 24.9 | dict | 81.4 / 79.3 |
| ta | tam (Wiktionary) | CC BY-SA 4.0 | 1,652 | – | 173 | 50 | 499 | 18.7 | dict | 98.0 / 97.4 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | hin | 9,563 | 25 (0.26%) | 0 | 25 | 0 | 0 | 0 | 0 | 0 | 103 | 7,239 | 804 | 48 | 495 | 725 |
| or | ori | 6,219 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5,099 | 566 | 50 | 500 | 3 |
| sa | san | 6,839 | 18 (0.26%) | 0 | 18 | 0 | 0 | 0 | 0 | 0 | 390 | 3,323 | 369 | 50 | 483 | 961 |
| ta | tam | 2,386 | 4 (0.17%) | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 1,652 | 173 | 50 | 499 | 3 |

## Model input and output

- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by `text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.
- Characters seen fewer than 2 times in train + eSpeak words are `<unk>`: `ଊଐଔஃ`
- **Output:** `<bos>`, local tokens with `ˈ ˌ` before and `ː ˑ` (and tones) after the token they mark, `<eos>`. Lossless: every row decodes back to its TSV columns (checked by `training.data.dataset`).
- **Source tag:** a plain input token naming where a training row's labels come from. Nothing calls eSpeak NG at inference.

## Sampling (`TrainBatches` defaults)

- A base language (es, es-419 and es-MX are one) gets weight n^0.3; eSpeak NG rows count half in n.
- No base language gets more than twice the even share; the excess goes to the others.
- eSpeak NG rows are at most half of a language's draws (all of them for a language with no dictionary).
- Rows of each (language, source) are drawn without repeats until all are seen; token-budget batches (16,384 ids); rows over 64 input or 96 output ids are left out (0).

## Rebuild

```sh
bash scripts/build_espeak.sh                                   # pinned eSpeak NG
python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt
python training/preprocessing/espeak_generate.py
python training/preprocessing/prepare_dicts.py --lang-group brahmic
python -m training.data.vocab --lang-group brahmic
python -m training.data.dataset --lang-group brahmic             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group brahmic --splits valid test
python -m training.data.describe --lang-group brahmic
```
