# Changelog

Versions follow [semantic versioning](https://semver.org/); before 1.0, a minor bump may change readings.

## 0.1.3 (planned): heteronyms beyond English

Nothing here is built yet.

- **Japanese.** The segmenter already gives UniDic's contextual reading of each word, so the work is to check how it handles
  kanji with several readings (生, 行, 人, 日, 方) and to report that reading instead of a context-free dictionary entry.
- **Mandarin and Cantonese polyphones** (行, 长, 得, 了, 还, 重). To be tried with the language model first; a sense-labeled
  polyphone set (CPP, g2pM) would need its license checked. Mandarin also needs a better word splitter first: 北京 is read character by
  character today.
- **Arabic, Persian, Hebrew, Urdu, Pashto** (unvocalized text). The reading depends on a vowel the spelling omits; this is
  diacritization, not the heteronym table, and may stay out of scope.
- **Other languages with real heteronyms:** Spanish (stress: *para*, *sabia*), French (*les fils*, *couvent*, *est*), German
  (*modern*, *Montage*, *umfahren*), Dutch, Portuguese (open or closed vowel: *almoço*), Russian (stress: *замок*,
  *мука*; the dictionary has no stress marks), Korean, Thai, Hindi. Each starts by counting how many words in its
  dictionary have more than one reading, to see whether it is worth a table.
- **Shared plumbing:** table rows, sense descriptions and a checked test set per language; a language is added to
  `heteronyms_auto` once the language model scores well on it.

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
