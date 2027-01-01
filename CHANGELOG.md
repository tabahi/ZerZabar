# Changelog

Versions follow [semantic versioning](https://semver.org/); before 1.0, a minor bump may change readings.

## 0.1.9 Unreleased

- **Added:** with `heteronyms_auto=True`, 736 more Urdu words are read from their sentence (دھن *dhan / dhun*, تیر *tīr / tair*, دکھ, کل, کھلا). Nobody listed
  them: their readings and training sentences come from Hindi text, which writes the vowels that Urdu leaves out. `word^N` picks among them in both
  modes. Without `heteronyms_auto` nothing changes. The words of the hand-made table keep their classifiers.
- **Changed:** 733 frequent Urdu words have another default vowel, taken from Hindi spelling: موت `mˈɔːt` (was `mˈoːt`), فیصلہ `fˈɛːsəla` (`fˈeːsəla`), شاہد
  `ʃˈaːhɪd` (`ʃˈaːhəd`), ہے `hˈɛː` (`hˈeː`). They are in `sources/own_readings.tsv` and need the rebuilt word table of the abjad model. Not checked by ear.
- **Changed:** the heteronyms of one sentence share one pass of the language model. Urdu sentences still take longer than before, as more words ask.

## 0.1.8
- **Changed:** `ɚ` in IPA you write yourself (pins, `[[ipa]]`, BFA's IPA input) is read as `ɝ` in the latin group, which has no `ɚ`. It was refused, or
  became `<unk>`. The token lists, the models and the readings of ordinary text are unchanged.
- **Added:** [phoneme guides](docs/phoneme-guides/README.md), moved here from BFA, and the scripts that generate them.

## 0.1.7

- **Added:** three tokens at the end of the abjad group's list: `ɽ` (90), `ĩ` (91), `ũ` (92). Tokens 0 to 89, the other groups and the 270 gold
  tokens are unchanged. An aligner trained on 90 abjad tokens does not fit the new list; BFA refuses it.
- **Changed:** Urdu and Sindhi: ڑ and ڙ are `ɽ`, not `r` (لڑکی `lˈʌɽkˌiː`). Urdu only: a final ں makes the vowel nasal instead of adding `n` (نہیں `nahˈĩː`),
  ص is `s`, ظ and ذ are `z`, and an aspirate that eSpeak NG split is one sound (بھولی `bʰˈuːli`, was `bhˈuːli`). Needs the new abjad model, `v001_abjad_s`.
- **Added:** 12 Urdu readings corrected by ear (ختم, خواہش, پھول, ...) and یوں, in `sources/own_readings.tsv`.
- **Changed:** the abjad model is retrained from the last one. On the corrected test words Urdu goes from 84.9% to 90.3% right and Sindhi from 94.6% to 99.0%
  (network alone); Persian, Pashto, Syriac and Uyghur stay within a point. Arabic keeps its own model.

##  0.1.6 Unreleased

- **Added:** `G2P(offline=True)` takes every Hugging Face Hub file from the cache (`$HF_HOME`) only and never the network: the models, and with
  `heteronyms_auto=True` its language model. A file that is not cached raises `FileNotFoundError` naming it. A `models_dir` needs no Hub anyway.
- **Added:** `G2P(hf_token='hf_...')`, a Hub read token, for the rate limit the Hub gives callers who send none — and to stop its
  `Warning: You are sending unauthenticated requests to the HF Hub`. `$HF_TOKEN` does the same; `offline=True` also silences it, making no request.
- **Added:** `zerzabar.Languages`, the language questions without the models: `supports()`, `resolve()`, `langs` and `lang_info()` from the manifest
  alone, loading no model file and importing no torch. `G2P` is a `Languages`, so those methods are unchanged on it.

## 0.1.5 `heteronyms_auto` now uses classifiers

Code and table only: the model files are those of 0.1.3.

- **Fixed:** English *houses* is read `hˈaʊzɪz`, noun or verb. 0.1.4 read the plural noun with s. It is no longer a heteronym.
- **Added:** Urdu words written in pieces are joined when one piece would be taken for a heteronym (ملا قات is read as ملاقات): the 94 in
  `mappings/broken_words.tsv`. In text only; a list of words is kept as given.
- **Added:** a Mandarin character named by a word that has it is read as in that word (银行的行 `xɑŋ˧˥`, 快乐的乐 `lɤ˥˩`), with or without `heteronyms_auto`.
- **Added:** a third reading of Urdu میل: `mˈɛːl`, dirt or earwax, besides mail (`mˈeːl`) and mile (`mˈiːl`).
- **Changed:** `heteronyms_auto=True` no longer asks Qwen3.5-4B through llama-cpp-python. A small model (Qwen3-0.6B, 1.5 GB; for Urdu and Russian Qwen3-1.7B, 4 GB; by
  `transformers`: `pip install "ZerZabar[auto]"`) reads the sentence and classifiers in the package pick the reading (`readings.py`). About 0.2
  seconds per heteronym on a CPU, before several. Right in 98% of 1,039 English book and news sentences (before 97%). On the hand-written
  test sentences, full of rare readings, 99% in English (as before), 94% in Urdu (before 91%), 94% in French (88%), 98% in Russian (87%), 99% in Mandarin (93%) and in traditional Mandarin (96%); the default there 50 to 53%.
- **Fixed:** `tonal` was False for twelve fallback languages whose dictionaries have tones: Dungan, Hmong Daw, Khumi Chin, Lao,
  Limburgish, Lue, Namuyi, Shan, Tai Dam, Tibetan, Zhuang and Zou. It now says for every language whether `tone` is filled.
- **Removed:** Burmese (`my`). It raises `UnsupportedLanguageError`. `lang_codes.is_tonal` no longer takes `diacritic_tone`.
- **Removed:** `G2P(heteronyms_model=...)`, the GGUF file of the old way.

## 0.1.4: English nouns and verbs

Code and table only: the model files are those of 0.1.3.

- **Fixed:** English *use*, *house*, *close*, *excuse*, *abuse* and their plurals are read with s (noun) or z (verb) by the words
  around them (`zerzabar/voicing.py`), with or without `heteronyms_auto`. Before, *we use* was read `jˈus`. Right in 97% of 497
  book and news sentences checked by hand; the default reading 73%, the language model 85%. `by` in `Result.heteronyms` is `context`.
- **Fixed:** 91 English noun / verb forms that differ in stress or a vowel (*record*, *subject*, *suspect*, *project*, *estimate*, *separate*)
  are read by the words around them when those settle it; *to record* was read as the noun. Else the default, as before. On 1,039 book
  and news sentences: 93% right, the default alone 74%. With `heteronyms_auto` the language model (97%) still decides these.
- **Changed:** the default reading of *live* is now the verb `ɫˈɪv`, of *tears* the ones cried `tˈɪɹz`: in recordings of books these
  are about nine in ten. `live^1` / `live^2` and `tears^1` / `tears^2` have therefore swapped meaning.
- **Added:** *excuses*, *misuse*, *misuses* and *reuse* to the English table. *excuses* was always read with z.

## 0.1.3: heteronyms beyond English

Heteronyms in French, Urdu, Mandarin and Russian, and corrected dictionary readings in those languages, German and Arabic.
The corrected readings are in the model files (Hub tag `v0.1.3`); the networks of German and Arabic are unchanged.

### French

- **Added:** a French heteronym table (*est*, *fils*, *couvent*, *os*, the `-ent` and `-tions` verbs), with
  `heteronyms_auto` for French. *plus* keeps its usual reading: the model misread it in news text.
- **Fixed:** common words that were read with the dictionary's first reading, whatever it was: *il est* was `ɛst`,
  *le président* `pʁezid`, *excellent* `ɛksel`, *options* `ɔptjɔ̃`; and by `sources/own_readings.tsv`, *un* (was `yn`),
  *porter* (was `pɔʁtɛʁ`), *dos*, *fasse*, *fassent*, *bal*, *toc*, *bof*, *transit*.
- **Added:** `tests/data/heteronyms_fr.txt`, 171 hand-written sentences (not yet checked by a native reader), and
  `python scripts/eval_heteronyms.py --lang fr`. First dictionary variant 48%, default readings 51%, with the model 88%.
- **Fixed:** *intentions*, *éditions*, *exceptions*, *mentions*, *collections*, *transitions*, *attentions*, *connections*
  (were read as the verb, `-tjɔ̃`), *messieurs*, *fier*; and what the model is told about *pressent*.

### Urdu

- **Added:** an Urdu table of 23 words (کیا، ہوا، رہا، دور، ملک، قسم، چین، بن، بنا ...), with `heteronyms_auto` for Urdu.
  کیا and سر keep their usual reading: the model misread them.
- **Fixed:** frequent words with a wrong reading: کا (was `ˈaː`), کو (was `ˈoː`), قسم (was "oath"), چین, پیر, تیر, پھر,
  ممالک, عمران, سید, محکمہ, چیئرمین, یونیورسٹی and others. اس and ان have a second reading: `اس^2` is `ʊs`.
- **Changed:** `tests/data/heteronyms_ur.txt` rewritten: 162 hand-written sentences (not yet checked by a reader of Urdu).
  Default readings 50%, with the model 91%.
- **Not possible:** میں "in" and "I" read the same; the phoneme set of this script group has no `ɛ̃`.

### Mandarin

- **Fixed:** about 700 frequent characters, simplified and traditional, that were read with an arbitrary first reading: 区 (was
  `oʊ˥˥`), 体 (`bən˥˩`), 万 (`mɔ˥˩`), 队 (`sweɪ˥˩`), 北, 风, 县, 百. On single characters in unseen news and web text, agreement with
  pypinyin went from 92.4% to 98.4% (`zh`) and from 90.3% to 99.1% (`zh-Hant`), five characters it misreads or that change by tone rules left out.
- **Fixed:** words with a Taiwan or wrong reading first in `zh` (研究, 质量, 信息, 期间, 星期), and 中的, 利用, 那些.
- **Added:** 127 words the dictionary lacked, so they are no longer read character by character: 重庆, 成都, 长江, 反应, 部长, 度假, 各地.
- **Added:** a table of 21 characters (长, 为, 得, 地, 行, 还, 重, 都 ...; 19 in traditional), with `heteronyms_auto` for `zh` and
  `zh-Hant`. 乐 and 藏 keep their usual reading: the model misread them in news text.
- **Added:** `tests/data/heteronyms_zh.txt` (135 hand-written sentences) and `heteronyms_zh-Hant.txt` (70), not yet checked by a
  native reader. Default readings 53%, with the model 93% and 96%.
- **Not done:** tone changes of 不 and 一; rare characters; a better word splitter (发展 is still two characters).

### Russian

- **Fixed:** ё printed as е, as nearly all texts do. *еще*, *ее*, *идет*, *самолет* were not in the dictionary, which spells
  *ещё*, and the network read them without ё (`jeɕːe`, `je`). 13,721 such spellings now have the reading of the ё word.
  A spelling that is also a word of its own (*все*, *небо*) keeps its reading.
- **Fixed:** about 340 frequent words with a wrong or rare first reading (*все* was `fsʲɵ`, *уже* `uʐɨ`, *после*, *когда*, *города*,
  *только*), and about 100 the dictionary lacked and the network stressed wrongly (*которых*, *самые*, *разных*, *первая*), with
  some abbreviations (*РФ*, *ВСУ*, *МЧС*). About 7% of the words in news text changed their reading.
- **Added:** a table of 102 words with `heteronyms_auto` for Russian: *замок*, *стоит*, *все* (all, everything), *среду*, and
  nouns whose genitive singular is spelled like the plural (*страны* `strɐnɨ`, `stranɨ`). *войны*, *воды*, *слова*, *земли*, *села*,
  *начала* and *часа* keep their usual reading: the model misread them in news text.
- **Added:** `tests/data/heteronyms_ru.txt`, 367 hand-written sentences (not yet checked by a native reader). Default
  readings 50%, with the model 87%. On 200 news sentences with a frequent table word, read by eye: 80% and 88%, before the
  seven words above were left out.

### German

- **Fixed:** faults the German dictionary had in every word of a kind, in about 112,000 of its 278,000 words: *ei* read as two
  vowels (*Seite* `zˈəiːtə`, *beiden* `bəʔˈiːdən`), doubled consonants (*stellen* `ʃtˈɛllən`), *Mannschaft* `mˈannstshaft`, *weitere*
  `vˈəiːtɐ̯ə`, *diese* `dˈiəsə`, *steht* with a short vowel, *-stadt* and *-stelle* without `ʃ`. The rules are in `training/preprocessing/german.py`.
- **Fixed:** about 2,300 frequent words, most of them for their stress: *es* (was the letter name), *wo*, *viele*, *Polizei* (was `pˈoːlitsae`), *zurück*, *Politik*, *Problem*, *arbeitet*,
  *Projekt*. In news text the stressed syllable agrees with eSpeak NG's in 97% of the words of two or more syllables (was
  84%), and the sounds with Wiktionary's in 98.5% (was 94.1%).
- **Added:** *Weg* (way, `veːk`) and *weg* (away, `vɛk`) are told apart by the capital letter. German has no heteronym table.

### Arabic

- **Fixed:** about 700 of the most frequent words, 18% of the words in news text: من (was `man`), إلى (`ʔilan`), هو (`fahuwa`), التي, هذه,
  كانت, حتى, يكون. Not yet checked by a reader of Arabic. من has a second reading: `من^2` is `man`.
- **Not done:** vowels that only the sentence decides, case endings; ض is still read as `d`.

### Not in this release

- **Japanese.** The segmenter already gives UniDic's contextual reading of each word, so the work is to check how it handles
  kanji with several readings (生, 行, 人, 日, 方) and to report that reading instead of a context-free dictionary entry.
- **Cantonese** characters with several readings: not looked at.
- **Persian, Hebrew, Pashto** (unvocalized text). The reading depends on a vowel the spelling omits; this is
  diacritization, not the heteronym table, and may stay out of scope.
- **Others:** Dutch, Italian, Portuguese (open or closed vowel: *almoço*),
  Korean, Thai, Hindi. Spanish has only 3 dictionary words with more than one reading.

## 0.1.2: English heteronyms

- **New:** `G2P(heteronyms_auto=True)` (also per call): a language model reads each English heteronym from its sentence
  (*we stayed inside and read books* `ɹˈɛd`). Qwen3.5-4B quantized to Q6_K, 3.5 GB, downloaded on first use from
  [Tabahi/Qwen3.5-4B-Q6_K-quantized](https://huggingface.co/Tabahi/Qwen3.5-4B-Q6_K-quantized) and run by
  `llama-cpp-python`, on the GPU (CUDA, MPS) when it can, else the CPU. Off by default. `G2P(heteronyms_model=...)` takes a local file.
- **Changed:** a word with several dictionary readings used to be read with the first one, whatever it was. The 116 word
  forms of the heteronym table (`zerzabar/mappings/heteronyms.tsv`) now get their usual reading: the noun, or the verb
  for words used mostly as verbs (*refuse*, *produce*, *convert*, *learned*). *lead* is now `ɫˈid` (was the metal). The
  table is built by `scripts/build_heteronyms.py` from eSpeak NG's English rules (GPL-3.0-or-later; credited in
  `NOTICE.md`).
- **Changed:** `G2P(device=...)` now defaults to `'auto'` (CUDA, else MPS, else CPU; it was `'cpu'`) and places every
  model, the language model included. `'cuda:1'` picks a GPU.
- **Added:** `word^N` in text to pick a reading, `[[ipa]]` to give one exactly, `G2P.variants(word, lang)`,
  `Result.heteronyms`, `HeteronymWarning` (once per word, when a default is used).
- **Added:** marks in the text for the stress, length and tone layers: `!` before a letter, `~` after it, `=55` (tone,
  only where the language's dictionary has it); `G2P.tones(lang)`, `MarkWarning`. `!` and `~` work where there is a
  letter-to-sound table (`zerzabar/align.py`): English (98% of letters right on 100 held-out hand-aligned words), French,
  Spanish, German, Russian, Arabic and Urdu (97-100% on 13 or 14 held-out words each).
- **Added:** `python -m zerzabar.heteronyms MODEL.pt` checks the table against a model's lexicon.
- **Packaging:** `mappings/*.tsv` is now package data.
- **Added:** a test set of heteronym sentences, `tests/data/heteronyms_en.txt` (405 hand-written sentences, 70 words),
  and `python scripts/eval_heteronyms.py`. First dictionary variant 47%, default readings 52%; see
  `--auto` for the model.

## 0.1.1

- Fallback model: 162 more languages, and an approximate reading (`Result.approximate`) for any other.
- Arabic joined the abjad group (own fine-tune).
- One-letter words (Russian *к*, *с*, *в*; Chinese 的, 不, 大) read as words, not letter names
  (`sources/own_readings.tsv`).
- Slavic one-letter prepositions take the voicing of the next word (*к дому* `ɡ`; source `context`).
- Number words for more languages.
- `config.json` on the Hub, for download counts.

## 0.1.0

First release: dictionary-first G2P with one network per writing system, 91 languages.
