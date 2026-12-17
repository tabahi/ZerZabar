# Training data: `cjk`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **3 languages**, local inventory of 54 tokens (gold fingerprint `9438371ed6dd`), 50 of them used.
- **Training:** 140,165 dictionary words (165,040 rows, one per pronunciation variant) and 0 eSpeak NG words (0 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 3,000, dev 150, test 1,500 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `8e4d813ca73a`): input 26131 ids (26124 characters, 3 language tags, 2 source tags, `<pad>` `<unk>`); output 66 ids.
- **Files:** `tmp/preprocessed/cjk/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| yue | yue (ipa-dict yue) | CC BY 3.0; Unicode License | 54,633 | – | 1,000 | 50 | 500 | 46.6 | dict | 80.6 / 80.6 |
| zh | zho-s (ipa-dict zh_hans) | CC BY 3.0; Unicode License | 41,120 | – | 1,000 | 50 | 500 | 26.3 | dict | 70.4 / 70.4 |
| zh-Hant | zho-t (ipa-dict zh_hant) | CC BY 3.0; Unicode License | 44,412 | – | 1,000 | 50 | 500 | 27.0 | dict | 64.6 / 64.6 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yue | yue | 66,031 | 7 (0.01%) | 0 | 1 | 0 | 0 | 0 | 0 | 6 | 0 | 54,633 | 1,000 | 50 | 500 | 8,260 |
| zh | zho-s | 52,898 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41,120 | 1,000 | 50 | 500 | 5,700 |
| zh-Hant | zho-t | 57,523 | 2 (0.00%) | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 3 | 44,412 | 1,000 | 50 | 500 | 6,493 |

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

## Notes

- zh (Simplified) and zh-Hant (Traditional) are one Mandarin dictionary in two scripts; words held out by one are removed from the other's train (same spelling, or the same reading of 5+ phones). Single characters written differently in the two scripts can still be in both.
- The input vocabulary keeps characters seen at least twice (vocab --min-char-count 2): 22,945 characters.
- Cantonese loses 3.65% of its variants to a round-trip quirk (a tone mark before a syllable-final p/t/k).
- Min Nan (nan) is registered in this group but has no dictionary.

## Rebuild

```sh
bash scripts/build_espeak.sh                                   # pinned eSpeak NG
python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt
python training/preprocessing/espeak_generate.py
python training/preprocessing/prepare_dicts.py --lang-group cjk
python -m training.data.vocab --lang-group cjk
python -m training.data.dataset --lang-group cjk             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group cjk --splits valid test
python -m training.data.describe --lang-group cjk
```
