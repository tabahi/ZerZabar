# Training data: `cyrillic`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **12 languages**, local inventory of 127 tokens (gold fingerprint `9438371ed6dd`), 123 of them used.
- **Training:** 754,647 dictionary words (771,752 rows, one per pronunciation variant) and 0 eSpeak NG words (0 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 10,820, dev 600, test 5,992 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `9188d1725e6e`): input 106 ids (90 characters, 12 language tags, 2 source tags, `<pad>` `<unk>`); output 130 ids.
- **Files:** `tmp/preprocessed/cyrillic/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| ady | ady (Wiktionary) | CC BY-SA 4.0 | 3,850 | – | 427 | 50 | 499 | 4.5 | dict | 80.4 / 79.2 |
| ba | bak (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 21,348 | – | 972 | 50 | 500 | 7.5 | dict | 100.0 / 100.0 |
| be | bel (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 74,319 | – | 1,000 | 50 | 499 | 10.9 | dict | 100.0 / 100.0 |
| bg | bul (Wiktionary) | CC BY-SA 4.0 | 29,209 | – | 1,000 | 50 | 500 | 8.3 | dict | 93.2 / 93.2 |
| hbs | hbs-latn (Wiktionary) | CC BY-SA 4.0 | 19,987 | – | 962 | 50 | 500 | 4.6 | dict | 77.2 / 68.8 |
| hbs-Cyrl | hbs-cyrl (Wiktionary) | CC BY-SA 4.0 | 18,942 | – | 945 | 50 | 500 | 4.5 | dict | 75.6 / 64.2 |
| kk | kaz (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 55,483 | – | 1,000 | 50 | 500 | 10.0 | dict | 100.0 / 100.0 |
| mk | mac (Wiktionary) | CC BY-SA 4.0 | 5,710 | – | 597 | 50 | 497 | 5.0 | dict | 97.4 / 97.4 |
| ru | rus (Wiktionary) | CC BY-SA 4.0 | 386,168 | – | 1,000 | 50 | 500 | 18.1 | dict | 95.2 / 95.2 |
| sr | srp (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 75,831 | – | 966 | 50 | 498 | 11.0 | dict | 99.8 / 99.8 |
| tt | tat (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 54,958 | – | 1,000 | 50 | 499 | 9.9 | dict | 100.0 / 100.0 |
| uk | ukr (Wiktionary) | CC BY-SA 4.0 | 8,842 | – | 951 | 50 | 500 | 5.8 | dict | 83.6 / 83.6 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ady | ady | 4,895 | 8 (0.16%) | 0 | 8 | 0 | 0 | 0 | 0 | 0 | 12 | 3,850 | 427 | 50 | 499 | 34 |
| ba | bak | 24,940 | 20 (0.08%) | 0 | 18 | 0 | 0 | 0 | 0 | 2 | 83 | 21,348 | 972 | 50 | 500 | 3 |
| be | bel | 84,862 | 24 (0.03%) | 0 | 19 | 0 | 0 | 0 | 0 | 5 | 103 | 74,319 | 1,000 | 50 | 499 | 6 |
| bg | bul | 31,782 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 | 29,209 | 1,000 | 50 | 500 | 956 |
| hbs | hbs-latn | 23,517 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 19,987 | 962 | 50 | 500 | 574 |
| hbs-Cyrl | hbs-cyrl | 22,543 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 27 | 18,942 | 945 | 50 | 500 | 545 |
| kk | kaz | 62,393 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 87 | 55,483 | 1,000 | 50 | 500 | 6 |
| mk | mac | 6,878 | 19 (0.28%) | 2 | 17 | 0 | 0 | 0 | 0 | 0 | 1 | 5,710 | 597 | 50 | 497 | 3 |
| ru | rus | 402,586 | 10 (0.00%) | 0 | 4 | 0 | 1 | 0 | 0 | 5 | 32 | 386,168 | 1,000 | 50 | 500 | 14,229 |
| sr | srp | 88,590 | 371 (0.42%) | 0 | 346 | 0 | 0 | 0 | 0 | 25 | 111 | 75,831 | 966 | 50 | 498 | 5 |
| tt | tat | 63,390 | 4 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 124 | 54,958 | 1,000 | 50 | 499 | 7 |
| uk | ukr | 10,563 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 8,842 | 951 | 50 | 500 | 178 |

## Model input and output

- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by `text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.
- Characters seen fewer than 25 times in train + eSpeak words are `<unk>`: `’śq²³ѳѐâѝѯѵπéμωôβαφλθµ`
- **Output:** `<bos>`, local tokens with `ˈ ˌ` before and `ː ˑ` (and tones) after the token they mark, `<eos>`. Lossless: every row decodes back to its TSV columns (checked by `training.data.dataset`).
- **Source tag:** a plain input token naming where a training row's labels come from. Nothing calls eSpeak NG at inference.

## Sampling (`TrainBatches` defaults)

- A base language (es, es-419 and es-MX are one) gets weight n^0.3; eSpeak NG rows count half in n.
- No base language gets more than twice the even share; the excess goes to the others.
- eSpeak NG rows are at most half of a language's draws (all of them for a language with no dictionary).
- Rows of each (language, source) are drawn without repeats until all are seen; token-budget batches (16,384 ids); rows over 64 input or 96 output ids are left out (0).

## Notes

- ba, be, kk, sr and tt dictionaries are themselves eSpeak NG output (origin column): CharsiuG2P scores 100 on most of them.
- sr (Serbian, eSpeak NG) and hbs/hbs-Cyrl (Serbo-Croatian, Wiktionary) are treated as siblings for held-out words. hbs is written in Latin script but sits in this group.
- No eSpeak NG rows are added: the dictionaries are large, and the languages eSpeak NG matches already use its output.

## Rebuild

```sh
bash scripts/build_espeak.sh                                   # pinned eSpeak NG
python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt
python training/preprocessing/espeak_generate.py
python training/preprocessing/prepare_dicts.py --lang-group cyrillic
python -m training.data.vocab --lang-group cyrillic
python -m training.data.dataset --lang-group cyrillic             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group cyrillic --splits valid test
python -m training.data.describe --lang-group cyrillic
```
