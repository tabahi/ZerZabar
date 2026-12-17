# Training data: `other_alphabetic`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **7 languages**, local inventory of 104 tokens (gold fingerprint `9438371ed6dd`), 100 of them used.
- **Training:** 132,544 dictionary words (196,624 rows, one per pronunciation variant) and 0 eSpeak NG words (0 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 6,291, dev 350, test 3,493 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `da883a5449f1`): input 1965 ids (1954 characters, 7 language tags, 2 source tags, `<pad>` `<unk>`); output 107 ids.
- **Files:** `tmp/preprocessed/other_alphabetic/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| am | amh (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 3,182 | – | 353 | 50 | 500 | 9.2 | dict | 99.8 / 99.8 |
| el | gre (Wiktionary) | CC BY-SA 4.0 | 8,917 | – | 943 | 50 | 500 | 12.6 | dict | 78.8 / 78.8 |
| grc | grc (Wiktionary) | CC BY-SA 4.0 | 23,923 | – | 1,000 | 50 | 493 | 24.6 | dict | 18.1 / 17.8 |
| hy | arm-e (Wiktionary) | CC BY-SA 4.0 | 11,088 | – | 1,000 | 50 | 500 | 8.3 | dict | 90.8 / 90.8 |
| hy-west | arm-w (Wiktionary) | CC BY-SA 4.0 | 11,020 | – | 995 | 50 | 500 | 8.3 | dict | 96.6 / 96.6 |
| ka | geo (Wiktionary) | CC BY-SA 4.0 | 13,573 | – | 1,000 | 50 | 500 | 14.3 | dict | 100.0 / 100.0 |
| ko | kor (ipa-dict ko) | CC BY-SA | 60,841 | – | 1,000 | 50 | 500 | 22.8 | dict | 99.8 / 99.8 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| am | amh | 4,085 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3,182 | 353 | 50 | 500 | 0 |
| el | gre | 10,547 | 2 (0.02%) | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 18 | 8,917 | 943 | 50 | 500 | 96 |
| grc | grc | 90,222 | 572 (0.63%) | 0 | 572 | 0 | 0 | 0 | 0 | 0 | 540 | 23,923 | 1,000 | 50 | 493 | 23,727 |
| hy | arm-e | 14,177 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 11,088 | 1,000 | 50 | 500 | 120 |
| hy-west | arm-w | 14,040 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 11,020 | 995 | 50 | 500 | 77 |
| ka | geo | 15,123 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13,573 | 1,000 | 50 | 500 | 0 |
| ko | kor | 66,866 | 57 (0.09%) | 0 | 32 | 0 | 0 | 0 | 0 | 25 | 3 | 60,841 | 1,000 | 50 | 500 | 3,988 |

## Model input and output

- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by `text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.
- Characters seen fewer than 1 times in train + eSpeak words are `<unk>`: ``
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
python training/preprocessing/prepare_dicts.py --lang-group other_alphabetic
python -m training.data.vocab --lang-group other_alphabetic
python -m training.data.dataset --lang-group other_alphabetic             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group other_alphabetic --splits valid test
python -m training.data.describe --lang-group other_alphabetic
```
