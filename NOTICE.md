# Notices

## Code

ZerZabar is licensed under the GNU General Public License v3.0 (`LICENSE`).
Copyright (c) 2026 Tabahi.

## Data

The pronunciation data is not covered by the GPL. Each dictionary keeps the license of its source, listed per tag in
`sources/DICT_LICENSES.tsv` (written by `scripts/data_licenses.py` from `sources/PROVENANCE.tsv`). In short:

| source | dictionaries | license |
|---|---:|---|
| Wiktionary, via WikiPron or thai-g2p | 45 | CC BY-SA |
| Wiktionary, via WikiPron: the languages only the fallback model reads (tags `fallback:`) | 161 | CC BY-SA 4.0 |
| eSpeak NG output over Leipzig Corpora Collection word lists | 26 | generated; word lists CC BY 4.0 |
| ipa-dict and the sources it credits | 21 | MIT, CC BY 3.0, CC BY-SA 3.0, CC BY-SA, Unicode License, LGPL, LGPLLR, GPL-2.0-or-later (see below) |
| OpenSLR 29 (Swedish) | 1 | CC0 |
| OpenSLR 34 (Spanish) | 1 | Apache-2.0 |

Dictionaries removed because their license does not allow redistribution are listed in `sources/REMOVED.md`.

The compilation of the dictionaries in `sources/base_dicts/` and the train/dev/test split in `data/` come from
[CharsiuG2P](https://github.com/lingjzhu/CharsiuG2P), pruned of dictionaries whose license does not allow redistribution,
and are used under its MIT license:

    MIT License

    Copyright (c) 2022 jzhu

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.


### Third-party lexical resources

This publication incorporates lexical data from the following third-party open-source linguistic resources:

1. **PersPred (Persian Complex Predicates Database)**
   - Authors: Pollet Samvelian and Pegah Faghiri
   - License: Lesser General Public License For Linguistic Resources (LGPLLR)
   - Notice: Portions of the Persian lexical data are derived from the PersPred database. In accordance with
     Section 4 of the LGPLLR, this data remains governed by the terms of the LGPLLR rather than the primary GPL
     license of this project. Any modifications made to the PersPred dataset are documented and distributed in a
     machine-readable format alongside a copy of the LGPLLR text.
     The license text: `licenses/LGPLLR.txt`; the changes: `licenses/PersPred-CHANGES.json`.
2. **Kotus Modern Finnish Word List (Nykysuomen sanalista)**
   - Author: Institute for the Languages of Finland (Kotimaisten kielten keskus)
   - License: GNU Lesser General Public License (LGPL)
   - Notice: Portions of the Finnish lexical data are derived from the Kotus Modern Finnish Word List, originally
     published under the GNU LGPL and distributed in this project under the terms of the GNU General Public License
     (GPL) / GNU LGPL.
3. **Free Vietnamese Dictionary Project (FVDP) Wordlist**
   - Author: Hồ Ngọc Đức (Copyright © 1997–2003 The Free Vietnamese Dictionary Project)
   - License: GNU General Public License (GPL v2 or later)
   - Notice: Portions of the Vietnamese lexical data are derived from the Free Vietnamese Dictionary Project
     wordlist, licensed under the GNU General Public License (GPL v2 or later).

Extra training data is generated with eSpeak NG (`training/preprocessing/espeak_generate.py`, tags `espeak_gen:<lang>` in
`sources/DICT_LICENSES.tsv`) over Leipzig Corpora Collection word lists (CC BY 4.0). eSpeak NG's output is not covered
by its GPL, except for Pashto: its rows reproduce eSpeak NG's `dictsource/ps_list` lexicon, which is
GPL-3.0-or-later.

The English heteronym table (`zerzabar/mappings/heteronyms.tsv`, built by `scripts/build_heteronyms.py`) takes its word
list and its noun, verb and past-participle readings from eSpeak NG's English rules (`dictsource/en_list`,
GPL-3.0-or-later, [eSpeak NG](https://github.com/espeak-ng/espeak-ng), copyright its contributors), and the cue words in
`zerzabar/heteronyms.py` follow its `$verbf`, `$nounf` and `$pastf` word classes. They are distributed under the GPL-3.0-or-later
of this package. The French, Urdu, Mandarin and Russian rows of the table are written for ZerZabar.

Persian training data includes words from [KaamelDict](https://huggingface.co/datasets/MahtaFetrat/KaamelDict)
(Fetrat Qharabagh et al. 2024), released under the GNU General Public License (version not stated on its card). Only
its words missing from the Persian dictionary are used, for training only; they are listed in
`tmp/preprocessed/abjad/no_ship.tsv` and kept out of the lookup table in model files.

A model file (`<checkpoint_dir>/<name>.pt`) also carries its group's dictionary entries verbatim, as a lookup table
(`zerzabar/lexicon.py`): those entries keep their dictionaries' licenses (`sources/DICT_LICENSES.tsv`), so a model file
that ships them must carry the same attributions and, for CC BY-SA sources, the same license for that table. The
rows generated for training with eSpeak NG are not in the table, nor are Pashto's. Some dictionaries are themselves
eSpeak NG output (ur, sd, ug and 23 latin-script languages); their words found in eSpeak NG's own
`dictsource/<lang>_list` (GPL-3.0-or-later) are left out of the table too.

The word lists in `sources/wordlist/`, and the words of the 26 dictionaries generated with eSpeak NG, come from the
corpora downloaded from the [Leipzig Corpora Collection](https://wortschatz.uni-leipzig.de/en/download), licensed
under CC BY 4.0 by its terms of usage (https://wortschatz.uni-leipzig.de/en/usage). Data obtained through its web
interface is CC BY-NC and is not used here. The readings and classifiers in `zerzabar/mappings/readings_ur.*` are made from
its Hindi and Urdu sentences (hin_mixed_2019_300K, urd_*). Please cite:

    D. Goldhahn, T. Eckart and U. Quasthoff: Building Large Monolingual Dictionaries at the Leipzig Corpora
    Collection: From 100 to 200 Languages. In: Proceedings of the 8th International Language Resources and
    Evaluation (LREC'12), 2012.
