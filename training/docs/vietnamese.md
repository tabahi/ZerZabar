# Training data: `vietnamese`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **3 languages**, local inventory of 45 tokens (gold fingerprint `9438371ed6dd`), 39 of them used.
- **Training:** 198,399 dictionary words (198,399 rows, one per pronunciation variant) and 0 eSpeak NG words (0 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 3,000, dev 150, test 1,500 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `e2c03c54d4de`): input 103 ids (96 characters, 3 language tags, 2 source tags, `<pad>` `<unk>`); output 59 ids.
- **Files:** `tmp/preprocessed/vietnamese/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| vi | vie-n (ipa-dict vi_N) | generated; word list GPL-2.0-or-later | 66,214 | – | 1,000 | 50 | 500 | 33.3 | dict | 99.8 / 99.8 |
| vi-c | vie-c (ipa-dict vi_C) | generated; word list GPL-2.0-or-later | 66,085 | – | 1,000 | 50 | 500 | 33.3 | dict | 99.6 / 99.6 |
| vi-s | vie-s (ipa-dict vi_S) | generated; word list GPL-2.0-or-later | 66,100 | – | 1,000 | 50 | 500 | 33.3 | dict | 99.8 / 99.8 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vi | vie-n | 70,901 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66,214 | 1,000 | 50 | 500 | 0 |
| vi-c | vie-c | 70,901 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66,085 | 1,000 | 50 | 500 | 0 |
| vi-s | vie-s | 70,901 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66,100 | 1,000 | 50 | 500 | 0 |

## Model input and output

- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by `text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.
- Characters seen fewer than 25 times in train + eSpeak words are `<unk>`: `".*:'`
- **Output:** `<bos>`, local tokens with `ˈ ˌ` before and `ː ˑ` (and tones) after the token they mark, `<eos>`. Lossless: every row decodes back to its TSV columns (checked by `training.data.dataset`).
- **Source tag:** a plain input token naming where a training row's labels come from. Nothing calls eSpeak NG at inference.

## Sampling (`TrainBatches` defaults)

- A base language (es, es-419 and es-MX are one) gets weight n^0.3; eSpeak NG rows count half in n.
- No base language gets more than twice the even share; the excess goes to the others.
- eSpeak NG rows are at most half of a language's draws (all of them for a language with no dictionary).
- Rows of each (language, source) are drawn without repeats until all are seen; token-budget batches (16,384 ids); rows over 64 input or 96 output ids are left out (18).

## Rebuild

```sh
bash scripts/build_espeak.sh                                   # pinned eSpeak NG
python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt
python training/preprocessing/espeak_generate.py
python training/preprocessing/prepare_dicts.py --lang-group vietnamese
python -m training.data.vocab --lang-group vietnamese
python -m training.data.dataset --lang-group vietnamese             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group vietnamese --splits valid test
python -m training.data.describe --lang-group vietnamese
```
