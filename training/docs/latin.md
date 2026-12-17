# Training data: `latin`

Written by `training/data/describe.py` on 2026-12-17 (repo at `2f5d8f5` plus uncommitted work). Regenerate it rather than editing it.

## Summary

- **54 languages**, local inventory of 208 tokens (gold fingerprint `9438371ed6dd`), 202 of them used.
- **Training:** 4,238,006 dictionary words (4,305,537 rows, one per pronunciation variant) and 635,592 eSpeak NG words (635,592 rows), eSpeak NG 1.53.0 at commit `d16b1fc`.
- **Evaluation:** valid 44,763, dev 2,798, test 27,744 words. A word is right if it matches any of its variants.
- **Vocabulary** (`vocab.json`, hash `cc6c07f64438`): input 186 ids (128 characters, 54 language tags, 2 source tags, `<pad>` `<unk>`); output 211 ids.
- **Files:** `tmp/preprocessed/latin/` (`train/ espeak/ valid/ dev/ test/` `<lang>.tsv`, `meta.json`, `chars.tsv`, `vocab.json`, `report.md`, `cache/`). Not in git; rebuild with the commands at the end.

## Languages

`share` is the fraction of training draws (with the eSpeak NG part in brackets); `infer` is the source tag the language uses at inference; `CharsiuG2P` is the baseline's test word accuracy on tokens, and on tokens + stress + length.

| lang | dictionary (origin) | license | dict words | eSpeak words | valid | dev | test | share % | infer | CharsiuG2P test % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| af | afr (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 40,519 | 14,060 | 1,000 | 50 | 498 | 2.3 [0.6] | dict | 92.2 / 92.0 |
| ang | ang (Wiktionary) | CC BY-SA 4.0 | 7,361 | – | 791 | 50 | 498 | 1.3 | dict | 95.6 / 80.5 |
| arg | arg (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 3,138 | 10,133 | 347 | 49 | 497 | 1.2 [0.6] | dict | 98.0 / 96.4 |
| az | aze (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 68,184 | 2,226 | 1,000 | 50 | 500 | 2.6 [0.1] | dict | 100.0 / 100.0 |
| bs | bos (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 34,320 | 112,900 | 994 | 50 | 498 | 2.4 [1.2] | dict | 100.0 / 99.8 |
| ca | cat (Wiktionary) | CC BY-SA 4.0 | 22,665 | – | 993 | 50 | 496 | 2.4 | dict | 39.7 / 39.7 |
| cs | cze (Wiktionary) | CC BY-SA 4.0 | 25,234 | – | 964 | 50 | 500 | 1.9 | dict | 97.8 / 97.8 |
| cy | wel-nw (Wiktionary) | CC BY-SA 4.0 | 4,689 | – | 621 | 50 | 491 | 0.8 | dict | 71.5 / 69.5 |
| cy-sw | wel-sw (Wiktionary) | CC BY-SA 4.0 | 4,664 | – | 557 | 50 | 492 | 0.8 | dict | 67.1 / 59.8 |
| da | dan (Wiktionary) | CC BY-SA 4.0 | 5,164 | – | 567 | 50 | 493 | 1.3 | dict | 54.6 / 49.5 |
| de | ger (CharsiuG2P dictionaries (deu.tsv)) |  | 276,685 | – | 1,000 | 50 | 500 | 3.9 | dict | 96.2 / 95.2 |
| egy | egy (Wiktionary) | CC BY-SA 4.0 | 1,383 | – | 140 | 50 | 432 | 0.9 | dict | 57.6 / 57.4 |
| en | eng-us (ipa-dict en_US) | MIT | 124,371 | – | 1,000 | 50 | 500 | 3.2 | dict | 77.6 / 69.2 |
| enm | enm (Wiktionary) | CC BY-SA 4.0 | 2,796 | – | 298 | 50 | 467 | 1.2 | dict | 42.2 / 32.8 |
| eo | epo (ipa-dict eo) | MIT | 21,696 | – | 998 | 50 | 500 | 1.8 | dict | 100.0 / 100.0 |
| es | spa (ipa-dict es_MX) | MIT | 591,340 | – | 1,000 | 50 | 500 | 1.6 | dict | 100.0 / 100.0 |
| es-419 | spa-latin (Santiago Spanish Lexicon (OpenSLR 34)) | Apache-2.0 | 89,221 | – | 1,000 | 50 | 500 | 0.9 | dict | 100.0 / 100.0 |
| es-MX | spa-me (ipa-dict es_MX) | MIT | 591,322 | – | 1,000 | 50 | 500 | 1.6 | dict | 100.0 / 100.0 |
| et | est (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 77,167 | 33,129 | 992 | 50 | 498 | 2.8 [0.9] | dict | 99.6 / 99.4 |
| eu | eus (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 25,378 | 3,832 | 1,000 | 50 | 499 | 2.0 [0.3] | dict | 99.8 / 99.0 |
| fi | fin (ipa-dict fi) | generated; word list LGPL | 91,220 | – | 1,000 | 50 | 500 | 2.8 | dict | 100.0 / 99.6 |
| fr | fra (ipa-dict fr_FR) | MIT | 242,171 | – | 1,000 | 50 | 500 | 2.1 | dict | 99.4 / 99.4 |
| fr-CA | fra-qu (ipa-dict fr_QC) | MIT | 242,184 | – | 1,000 | 50 | 500 | 2.1 | dict | 99.6 / 99.6 |
| ga | gle (Wiktionary) | CC BY-SA 4.0 | 3,201 | – | 355 | 50 | 471 | 1.2 | dict | 43.9 / 39.3 |
| gl | glg (Wiktionary) | CC BY-SA 4.0 | 3,396 | – | 377 | 49 | 490 | 1.1 | dict | 72.7 / 72.7 |
| hu | hun (Wiktionary) | CC BY-SA 4.0 | 53,671 | – | 997 | 50 | 500 | 2.4 | dict | 99.0 / 98.4 |
| ia | ina (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 3,825 | 8,421 | 425 | 50 | 495 | 1.2 [0.6] | dict | 96.0 / 91.7 |
| id | ind (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 71,242 | 13,738 | 1,000 | 50 | 498 | 2.7 [0.4] | dict | 99.8 / 99.2 |
| io | ido (Wiktionary) | CC BY-SA 4.0 | 4,480 | – | 451 | 50 | 494 | 1.2 | dict | 77.1 / 77.1 |
| is | ice (Wiktionary), isl (ipa-dict is) | CC BY 3.0; CC BY-SA 4.0 | 62,938 | – | 1,000 | 100 | 997 | 2.5 | dict | 84.2 / 66.0 |
| it | ita (Wiktionary) | CC BY-SA 4.0 | 45,911 | – | 1,000 | 50 | 499 | 2.4 | dict | 82.4 / 82.4 |
| la | lat-clas (Wiktionary) | CC BY-SA 4.0 | 28,363 | – | 1,000 | 50 | 499 | 1.2 | dict | 95.2 / 94.0 |
| la-eccl | lat-eccl (Wiktionary) | CC BY-SA 4.0 | 28,195 | – | 1,000 | 50 | 499 | 1.2 | dict | 99.2 / 97.2 |
| lb | ltz (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 43,765 | 9,141 | 1,000 | 50 | 500 | 2.3 [0.4] | dict | 76.4 / 74.4 |
| lt | lit (Wiktionary) | CC BY-SA 4.0 | 10,944 | – | 978 | 50 | 498 | 1.5 | dict | 91.8 / 89.4 |
| mi | mri (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 4,119 | 1,291 | 444 | 50 | 489 | 1.2 [0.3] | dict | 100.0 / 99.8 |
| ms | msa (ipa-dict ma) | MIT | 26,663 | – | 1,000 | 50 | 500 | 1.9 | dict | 100.0 / 100.0 |
| mt | mlt (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 19,290 | 8,392 | 1,000 | 50 | 500 | 1.9 [0.6] | dict | 99.2 / 98.6 |
| nb | nob (ipa-dict nb) | MIT | 8,656 | – | 961 | 50 | 500 | 1.4 | dict | 85.6 / 75.8 |
| nl | dut (Wiktionary) | CC BY-SA 4.0 | 30,188 | – | 993 | 50 | 499 | 2.1 | dict | 86.8 / 86.4 |
| pap | pap (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 5,676 | 1,380 | 630 | 50 | 494 | 1.3 [0.2] | dict | 100.0 / 99.8 |
| pl | pol (Wiktionary) | CC BY-SA 4.0 | 69,982 | – | 1,000 | 50 | 498 | 2.6 | dict | 98.6 / 98.6 |
| pt | por-po (Wiktionary) | CC BY-SA 4.0 | 6,906 | – | 849 | 50 | 498 | 0.8 | dict | 70.3 / 70.3 |
| pt-BR | por-bz (Wiktionary) | CC BY-SA 4.0 | 6,780 | – | 837 | 50 | 495 | 0.8 | dict | 72.9 / 72.9 |
| se | sme (Wiktionary) | CC BY-SA 4.0 | 2,545 | – | 267 | 50 | 499 | 1.0 | dict | 98.8 / 90.2 |
| sk | slk (eSpeak NG), slo (Wiktionary) | CC BY-SA 4.0; generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 85,911 | – | 1,000 | 100 | 992 | 2.8 | dict | 61.2 / 50.0 |
| sl | slv (Wiktionary) | CC BY-SA 4.0 | 2,986 | – | 331 | 50 | 489 | 1.0 | dict | 58.3 / 56.2 |
| sq | sqi (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 50,555 | 213,085 | 1,000 | 50 | 500 | 2.7 [1.3] | dict | 99.8 / 99.6 |
| sv | swe (NST / Sprakbanken Swedish pronunciation ) | CC0 | 818,970 | – | 1,000 | 50 | 500 | 4.2 | dict | 32.2 / 29.0 |
| sw | swa (ipa-dict sw (91%; the rest not in the current release)) | MIT | 46,757 | – | 1,000 | 50 | 500 | 2.3 | dict | 97.6 / 97.6 |
| tk | tuk (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 11,049 | 12 | 1,000 | 50 | 496 | 1.5 [0.0] | dict | 98.2 / 96.4 |
| tl | tgl (Wiktionary) | CC BY-SA 4.0 | 5,828 | – | 627 | 50 | 496 | 1.3 | dict | 62.9 / 62.9 |
| tr | tur (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 71,115 | 139,440 | 1,000 | 50 | 500 | 2.9 [1.5] | dict | 99.2 / 99.2 |
| uz | uzb (eSpeak NG) | generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads) | 11,227 | 64,412 | 979 | 50 | 500 | 1.7 [0.8] | dict | 99.2 / 98.6 |

eSpeak NG rows carry license `generated; word lists CC BY 4.0 (Leipzig Corpora Collection downloads)` unless the table says otherwise (tags `espeak_gen:<lang>` in `sources/DICT_LICENSES.tsv`).

## eSpeak NG data

Generated by `training/preprocessing/espeak_generate.py`; only words not in the language's dictionary (any split) are kept. Word sources: Leipzig Corpora Collection packages (`leipzip_links.txt`, frequency at least 3), `sources/wordlist/`, eSpeak NG's own lexicon.

| lang | voice | eSpeak test agreement % | words in | from Leipzig | kept (not in dictionary) |
|---|---|---:|---:|---:|---:|
| af | af | 99.4 | 51,218 | 51,236 | 14,060 |
| arg | an | 100.0 | 14,162 | 10,140 | 10,133 |
| az | az | 98.4 | 71,941 | 2,226 | 2,226 |
| bs | bs | 99.8 | 148,762 | 112,937 | 112,900 |
| et | et | 99.6 | 111,863 | 33,133 | 33,129 |
| eu | eu | 100.0 | 30,754 | 3,832 | 3,832 |
| ia | ia | 100.0 | 13,219 | 8,426 | 8,421 |
| id | id | 100.0 | 86,529 | 13,737 | 13,738 |
| lb | lb | 99.8 | 54,455 | 9,216 | 9,141 |
| mi | mi | 100.0 | 6,396 | 1,621 | 1,291 |
| mt | mt | 100.0 | 29,242 | 8,395 | 8,392 |
| pap | pap | 100.0 | 8,230 | 1,380 | 1,380 |
| sq | sq | 100.0 | 265,201 | 213,105 | 213,085 |
| tk | tk | 100.0 | 12,608 | 10 | 12 |
| tr | tr | 98.2 | 212,126 | 139,490 | 139,440 |
| uz | uz | 100.0 | 75,747 | 64,590 | 64,412 |

## Preprocessing losses

From `report.md`. `dropped` = variants with a phoneme that has no token in this group's list; `leak` = dev/test words removed from train.

| lang | tags | variants in | dropped | no_gold | unk_local | special | empty | roundtrip | letter_name | too_long | leak | train words | valid | dev | test | multi-variant |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| af | afr | 48,811 | 31 (0.06%) | 0 | 1 | 0 | 0 | 0 | 0 | 30 | 137 | 40,519 | 1,000 | 50 | 498 | 11 |
| ang | ang | 8,854 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 7,361 | 791 | 50 | 498 | 121 |
| arg | arg | 4,393 | 5 (0.11%) | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 76 | 3,138 | 347 | 49 | 497 | 0 |
| az | aze | 78,714 | 4 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 128 | 68,184 | 1,000 | 50 | 500 | 38 |
| bs | bos | 39,677 | 25 (0.06%) | 0 | 0 | 0 | 0 | 0 | 0 | 25 | 96 | 34,320 | 994 | 50 | 498 | 6 |
| ca | cat | 55,829 | 4 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 528 | 22,665 | 993 | 50 | 496 | 21,066 |
| cs | cze | 26,778 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 25,234 | 964 | 50 | 500 | 30 |
| cy | wel-nw | 8,473 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 184 | 4,689 | 621 | 50 | 491 | 694 |
| cy-sw | wel-sw | 9,925 | 3 (0.03%) | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 299 | 4,664 | 557 | 50 | 492 | 1,468 |
| da | dan | 7,972 | 5 (0.06%) | 0 | 4 | 0 | 0 | 0 | 0 | 1 | 188 | 5,164 | 567 | 50 | 493 | 921 |
| de | ger | 278,849 | 41 (0.01%) | 0 | 2 | 5 | 0 | 0 | 0 | 34 | 3 | 276,685 | 1,000 | 50 | 500 | 174 |
| egy | egy | 3,403 | 9 (0.26%) | 0 | 6 | 1 | 0 | 0 | 0 | 2 | 211 | 1,383 | 140 | 50 | 432 | 223 |
| en | eng-us | 135,003 | 9 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 124,371 | 1,000 | 50 | 500 | 8,290 |
| enm | enm | 6,855 | 2 (0.03%) | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 375 | 2,796 | 298 | 50 | 467 | 1,453 |
| eo | epo | 23,304 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 21,696 | 998 | 50 | 500 | 0 |
| es | spa | 595,887 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 591,340 | 1,000 | 50 | 500 | 3 |
| es-419 | spa-latin | 91,119 | 1 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 89,221 | 1,000 | 50 | 500 | 1 |
| es-MX | spa-me | 595,887 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 591,322 | 1,000 | 50 | 500 | 3 |
| et | est | 87,552 | 100 (0.11%) | 0 | 62 | 0 | 0 | 0 | 0 | 38 | 109 | 77,167 | 992 | 50 | 498 | 21 |
| eu | eus | 30,816 | 7 (0.02%) | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 136 | 25,378 | 1,000 | 50 | 499 | 0 |
| fi | fin | 92,835 | 65 (0.07%) | 0 | 65 | 0 | 0 | 0 | 0 | 0 | 0 | 91,220 | 1,000 | 50 | 500 | 0 |
| fr | fra | 246,299 | 1 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 242,171 | 1,000 | 50 | 500 | 497 |
| fr-CA | fra-qu | 247,403 | 3 (0.00%) | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 1 | 242,184 | 1,000 | 50 | 500 | 469 |
| ga | gle | 7,328 | 5 (0.07%) | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 342 | 3,201 | 355 | 50 | 471 | 1,256 |
| gl | glg | 4,887 | 5 (0.10%) | 3 | 2 | 0 | 0 | 0 | 0 | 0 | 118 | 3,396 | 377 | 49 | 490 | 384 |
| hu | hun | 55,533 | 8 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 5 | 53,671 | 997 | 50 | 500 | 274 |
| ia | ina | 5,164 | 2 (0.04%) | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 66 | 3,825 | 425 | 50 | 495 | 0 |
| id | ind | 96,808 | 13 (0.01%) | 0 | 0 | 0 | 0 | 0 | 0 | 13 | 273 | 71,242 | 1,000 | 50 | 498 | 238 |
| io | ido | 6,382 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 146 | 4,480 | 451 | 50 | 494 | 676 |
| is | ice isl | 70,169 | 43 (0.06%) | 0 | 34 | 7 | 0 | 0 | 0 | 2 | 346 | 62,938 | 1,000 | 100 | 997 | 1,704 |
| it | ita | 52,920 | 2 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 121 | 45,911 | 1,000 | 50 | 499 | 4,900 |
| la | lat-clas | 32,715 | 96 (0.29%) | 0 | 94 | 0 | 0 | 0 | 0 | 2 | 31 | 28,363 | 1,000 | 50 | 499 | 1,130 |
| la-eccl | lat-eccl | 31,750 | 3 (0.01%) | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 14 | 28,195 | 1,000 | 50 | 499 | 514 |
| lb | ltz | 49,767 | 2 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 105 | 43,765 | 1,000 | 50 | 500 | 35 |
| lt | lit | 12,676 | 78 (0.62%) | 0 | 78 | 0 | 0 | 0 | 0 | 0 | 11 | 10,944 | 978 | 50 | 498 | 108 |
| mi | mri | 6,202 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 158 | 4,119 | 444 | 50 | 489 | 0 |
| ms | msa | 28,213 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 26,663 | 1,000 | 50 | 500 | 0 |
| mt | mlt | 23,337 | 7 (0.03%) | 0 | 1 | 0 | 0 | 0 | 0 | 6 | 109 | 19,290 | 1,000 | 50 | 500 | 9 |
| nb | nob | 10,262 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8,656 | 961 | 50 | 500 | 82 |
| nl | dut | 33,570 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41 | 30,188 | 993 | 50 | 499 | 1,616 |
| pap | pap | 8,005 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 137 | 5,676 | 630 | 50 | 494 | 7 |
| pl | pol | 71,863 | 186 (0.26%) | 0 | 186 | 0 | 0 | 0 | 0 | 0 | 4 | 69,982 | 1,000 | 50 | 498 | 128 |
| pt | por-po | 9,800 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 88 | 6,906 | 849 | 50 | 498 | 444 |
| pt-BR | por-bz | 11,331 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 187 | 6,780 | 837 | 50 | 495 | 645 |
| se | sme | 3,387 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2,545 | 267 | 50 | 499 | 20 |
| sk | slk slo | 103,864 | 70 (0.07%) | 0 | 10 | 0 | 0 | 0 | 0 | 60 | 481 | 85,911 | 1,000 | 100 | 992 | 1,997 |
| sl | slv | 4,390 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 105 | 2,986 | 331 | 50 | 489 | 311 |
| sq | sqi | 59,662 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 121 | 50,555 | 1,000 | 50 | 500 | 25 |
| sv | swe | 822,706 | 23 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 23 | 2 | 818,970 | 1,000 | 50 | 500 | 2,000 |
| sw | swa | 48,307 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 46,757 | 1,000 | 50 | 500 | 0 |
| tk | tuk | 13,843 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 87 | 11,049 | 1,000 | 50 | 496 | 0 |
| tl | tgl | 7,824 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 105 | 5,828 | 627 | 50 | 496 | 583 |
| tr | tur | 81,928 | 22 (0.03%) | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 134 | 71,115 | 1,000 | 50 | 500 | 51 |
| uz | uzb | 13,878 | 0 (0.00%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 86 | 11,227 | 979 | 50 | 500 | 1 |

## Model input and output

- **Input:** `<lang:xx> <src:dict|espeak> c1 … cn`, characters NFC, lowercased and normalized by `text_normalization.normalize_word`. Numbers never reach the model: the runtime normalizer spells them out.
- Characters seen fewer than 25 times in train + eSpeak words are `<unk>`: `_аȝăлŏу³͡иоŧнбĭҳехрмņ<гдсэţºỳўŀγμẅẁ‌șꝶũĕ&чχƿәαβπδẃ鮥ªɗƶ>/вйштфк̓ģķǐȏ`
- **Output:** `<bos>`, local tokens with `ˈ ˌ` before and `ː ˑ` (and tones) after the token they mark, `<eos>`. Lossless: every row decodes back to its TSV columns (checked by `training.data.dataset`).
- **Source tag:** a plain input token naming where a training row's labels come from. Nothing calls eSpeak NG at inference.

## Sampling (`TrainBatches` defaults)

- A base language (es, es-419 and es-MX are one) gets weight n^0.3; eSpeak NG rows count half in n.
- No base language gets more than twice the even share; the excess goes to the others.
- eSpeak NG rows are at most half of a language's draws (all of them for a language with no dictionary).
- Rows of each (language, source) are drawn without repeats until all are seen; token-budget batches (16,384 ids); rows over 64 input or 96 output ids are left out (2).

## Notes

- es and es-MX are nearly the same dictionary (1,548 of 594k lines differ); with es-419 they share one sampling weight.
- The "dictionaries" of af, arg, az, bs, et, eu, ia, id, lb, mi, mt, pap, sk, sq, tk, tr and uz are themselves eSpeak NG output (origin column): for them `<src:dict>` and `<src:espeak>` rows come from the same kind of generator, an older eSpeak NG for the dictionary, the pinned one for the new words.
- CharsiuG2P scores low on sv (32%), da, en, pt and others even on words from its own training split: these dictionaries differ from the ones it was trained on. Compare the new model per language, not on the average.
- About 4,300 entries are several words (Welsh, Esperanto phrases); kept.
- Regional variants (es/es-419/es-MX, fr/fr-CA, pt/pt-BR, la/la-eccl, cy/cy-sw) had separate splits: words held out by one variant are now removed from every variant's train (sibling leak fix).

## Rebuild

```sh
bash scripts/build_espeak.sh                                   # pinned eSpeak NG
python training/preprocessing/fetch_leipzig.py --file leipzip_links.txt
python training/preprocessing/espeak_generate.py
python training/preprocessing/prepare_dicts.py --lang-group latin
python -m training.data.vocab --lang-group latin
python -m training.data.dataset --lang-group latin             # encode, cache, check
python training/eval/baseline_charsiu.py --lang-group latin --splits valid test
python -m training.data.describe --lang-group latin
```
