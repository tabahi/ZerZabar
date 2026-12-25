# How ZerZabar works

## Text to words

- **Spaced scripts** are split at spaces and punctuation. Apostrophes and hyphens belong to a word only inside it:
  `'don't'` gives *don't*, and French and Italian *l'homme*, *dell'anno* stay whole.
- **Unspaced scripts** are split with a segmenter: pythainlp (Thai), fugashi with UniDic (Japanese), pycantonese
  (Cantonese), khmer-nltk (Khmer), and longest match on the dictionary (Mandarin). Japanese words
  come back as their katakana readings (東京 → トーキョー), which is what the model reads. Some fallback languages written
  without spaces, such as Lao and Tibetan, have no segmenter: pass their words to `phonemize_words`.
- **Numbers** are read out in the language: cardinals, ordinals, years, decimals, percentages. Many fallback languages
  have no number words yet: there, digits get an empty reading, so write them out.
- **Case** is kept until lookup, so *US* is spelled out and *us* is not.

## How a word is read

`r.source` says which step read each word:

| source | what |
|---|---|
| `pin` | your own pin for the word |
| `spelled` | an all-caps acronym read letter by letter: NHS, IBM, ETFs (English) |
| `lexicon` | the dictionary in the model file (the first variant if it lists several, except for heteronyms) |
| `possessive` | word's / words': the word, plus s, z or ɪz (English) |
| `compound` | a hyphenated word not in the dictionary whose parts are: two-year |
| `model` | the neural network |
| `number` | digits read out in words, then each word as above: 1984, 3,5, 21st |
| `marker`, `inline` | your `word^N` or `[[ipa]]` in the text (`!`, `~` and `=N`, below, leave the source as it was) |
| `context` | a reading chosen by the neighbouring words: a one-letter Slavic preposition voiced or devoiced by the next word (Russian *к дому* `ɡ`, *в школе* `f`), or a heteronym read by its neighbours or by `heteronyms_auto` (below) |

### Heteronyms

A *heteronym* is spelled one way and said differently by meaning: English *record*, *live*, *use*, *read*. The words of
the heteronym table get their usual reading: in English the noun, or the verb for words used mostly as verbs (*refuse*,
*produce*, *live*). The table follows `rules=True`, and a pin wins.

| language | words | examples | default | `heteronyms_auto` |
|---|---|---|---|---|
| English | 120 | *record*, *live*, *object*, *read*, *lead*; plurals included | 83% | 99% |
| French | 68 | *est*, *fils*, *couvent*, *os*; verbs like *ils président*, *nous portions* | 51% | 94% |
| Urdu | 23 | دور (`dˈɔːr` era, `dˈuːr` far), قسم (type, oath), چین (China, peace) | 50% | 94% |
| Mandarin | 21 | 长 (`ʈʂʰɑŋ˧˥` long, `d͡ʐɑŋ˨˩˦` elder, grow), 还 (still, return), 行 (go, trade) | 53% | 99% |
| Mandarin, traditional | 19 | the same characters in `zh-Hant` | 53% | 99% |
| Russian | 102 | *замок* (`zamək` castle, `zɐmok` lock), *стоит*, *все*; *страны* (of the country, countries) | 50% | 98% |

The last two columns are the heteronyms read right in hand-written test sentences (`tests/data/heteronyms_*.txt`), which
use the rarer readings much more than ordinary text does: on 200 Russian news sentences the default was right in 80%. The
sentences in languages other than English have not been checked by a native reader.

- **English s / z:** *use*, *house*, *close*, *excuse*, *abuse*, *misuse*, *reuse* (and *uses*, *excuses* ...; not *houses*, which has z either way) end in s
  as a noun or adjective and in z as a verb. The words around them decide, always, with or without `heteronyms_auto`: *we use*
  `jˈuz`, *the use of* `jˈus`. On 497 book and news sentences read by hand (*misuse*, *reuse* and *excuses* not among them) this was
  right in 97%, the noun reading alone in 73%. Their source and `by` are `context`.
- **English nouns and verbs** that differ in stress or a vowel (*record*, *subject*, *suspect*, *project*, *estimate*, *separate*; 91
  forms) are read by the words around them too when `heteronyms_auto` is off: *we record* `ɹɪkˈɔɹd`, *the record* `ɹˈɛkɝd`. Where those
  words do not settle it (about a quarter of the time), the word keeps its default reading and `by` is `default`. On 1,039 book and
  news sentences: 98% right where the rule answered, 93% over all; the default alone 74%, `heteronyms_auto` 98%. *read*, *live*, *lead*,
  *wind* and words like them are not covered.
- **French:** an elided form (*l'est*) is one word and is not in the table.
- **Urdu:** a word written in pieces is joined first when one piece looks like a heteronym (ملا قات, *meeting*, is not ملا).
  اس and ان are not in the table, but `اس^2` gives `ʊs`. میں has one reading: the phoneme set cannot tell "in"
  from "I".
- **Mandarin:** the table matters only for a character the splitter leaves on its own: 银行 is a dictionary word.
  A character named by a word that has it is read as in that word: 银行的行, 快乐的乐.
- **Russian:** stress is not marked, but the reduced vowels show it. A word with ё is also found when it is spelled with
  е (*еще*, *идет*).
- **German** has no table. *Weg* (`veːk`, way) and *weg* (`vɛk`, away) are told apart by the capital letter.
- **Other languages** have no table yet.

With `G2P(heteronyms_auto=True)` the whole sentence decides, and the source is `context` when the pick is not the
dictionary's first. A small language model (Qwen3-0.6B; for Urdu and Russian Qwen3-1.7B) reads the sentence, and logistic regressions on its vector of the
word pick the reading; they come with the package (`mappings/heteronyms_auto.npz`). It needs `transformers`
(`pip install "ZerZabar[auto]"`) and downloads 1.5 GB at the first heteronym (4 GB for Urdu and Russian). It is asked only about words with other words
around them, so not in `ipa` with one word. It runs on the [device](#device) of `G2P`.

The classifiers were trained on sentences of the Leipzig corpora (news and web text) whose readings a larger model
(Qwen3.5-4B) had labelled. In the languages other than English, fixed phrases and grammar (Russian *от окна* is singular, French *nous portions* a verb) were put
above its labels, and sentences with the rarer readings were searched for. For these languages, *minute* and *sow*, everyday sentences were written as well. On sentences kept out of training they agree with it this often:

| | English | French | Urdu | Mandarin | traditional | Russian |
|---|---|---|---|---|---|---|
| default | 75% | 93% | 92% | 83% | 74% | 83% |
| `heteronyms_auto` | 95% | 99% | 98% | 95% | 93% | 98% |

For Russian this leaves out the 7% of sentences whose label the grammar rules made doubtful. On 79 other Russian news sentences, about half with
the rarer reading and marked by Claude, not by a native reader, 92% were right. The same check on unseen Mandarin sentences
gave 55 of 60, and 48 of 53 in traditional characters: most of the mistakes are a rarer reading picked where the usual one is meant.

They can be wrong, most of all for a reading that such text hardly ever has: French *est* (east). Words they
read no better than the default keep it, and `by` is then `default`: French *évident*; Russian *муку*; English *subordinates*.

### Choosing a reading

`word^N` picks the Nth reading of `g.variants(word, lang)`, counting from 1, so a word
with three readings takes `^1`, `^2` or `^3`. It works for any word with several readings, not only the heteronyms:

```python
g = zerzabar.G2P(heteronyms_auto=False, heteronyms_warn=True)    # the defaults
g.variants('read', 'en')                       # ['ɹˈid', 'ɹˈɛd']
g.variants('resume', 'en')                     # ['ɹizˈum', 'ɹɪzˈum', 'ɹˈɛzəmˌeɪ']
g.ipa('resume^3', 'en')                        # 'ɹˈɛzəmˌeɪ', the CV
g.phonemize('I read^2 a book', 'en')           # word^N in the text; beats the model and pins
g.phonemize('say [[ˈɹɛkɝd]] now', 'en')        # [[ipa]]: read exactly as written
```

A number past the end of the list is ignored, with a warning.

With auto off, a known heteronym gets its default reading, and a `zerzabar.HeteronymWarning` (once per
word) says which others there are. `r.heteronyms` lists every known heteronym in the result: the word's position, the
number read, the readings, and whether a `marker`, the `context` or the `default` chose it. Both options can also be
passed to `phonemize`, `phonemize_words` and `ipa`. The numbers follow the table or the dictionary and may change
between versions.

`context` needs the neighbouring words, so it applies in `phonemize`, `phonemize_words` and `ipa` with a list, not in
`ipa` with one word.

### Marks for stress, length and tone

Marks in the text set the `stress`, `length` and `tone` layers of a word; `r.ipa` changes with them.

| mark | where | sets |
|---|---|---|
| `!` | before a letter | primary stress on its sound; the word's other primary stress is removed |
| `~` | after a letter | its sound is long |
| `=N` | after a letter | the tone of its syllable, in digits (`=55`) |

```python
g.ipa('re!cord', 'en')                 # 'ɹɛˈkɝd'
g.ipa('boo~k', 'en')                   # 'bˈʊːk'
g.ipa('!Study', 'en')                  # 'ˈstədi': the marked letter, consonant or not
g.ipa('妈=214', 'zh')                  # 'ma˨˩˦'
g.ipa('ma=35', 'vi')                   # 'ma˧˥'
g.tones('zh')                          # the values =N takes: {'214', '3', '35', '51', '55'}
```

- A silent letter passes its mark to a vowel next to it (`lan!e`, `thou!gh`), and a diphthong takes it on its first part.
- `!` and `~` need to know which sound each letter stands for (`zerzabar/align.py`). There are tables for English,
  French, Spanish, German, Russian, Arabic and Urdu, regional variants (`es-MX`, `fr-CA`) included.
- `=N` works only in a language whose dictionary carries tone, with a value it uses. Anything else (`x=5` in English) is
  read as ordinary text. In a word of several syllables without a table, only Han characters can be told apart (one
  syllable each).
- A mark that cannot be applied gives a `zerzabar.MarkWarning`. Numbers, spelled acronyms and `[[ipa]]` take none.
- A `!` directly before a letter is always a mark, so a missing space (`Great!Now`) reads as stress, not as two words.
- Put marks before `^N`: `re!ad^2`.

The dictionary, the word rules and pins can each be switched off per call:

```python
g.phonemize(text, 'en', dictionary=False)        # the network alone
g.phonemize(text, 'en', rules=False, pins=False)
```

## Device

`G2P(device=...)` says where every model runs, the neural network and the heteronym language model alike:

| `device` | runs on |
|---|---|
| `'auto'` (default) | CUDA if there is one, else Apple's MPS, else the CPU |
| `'cpu'` | the CPU |
| `'cuda'`, `'cuda:1'` | that NVIDIA GPU |
| `'mps'` | Apple's GPU |

MPS has not been tested.

## The neural model

Words that no rule or dictionary knows are read by a small character-level Transformer, one per
[language group](docs/lang-groups.md). How it is built and run: [docs/model.md](docs/model.md).

## The dictionary

Every model file carries the pronunciation dictionary of its languages as a lookup table, so there is nothing else to
download. Where a source gets common words wrong, the table has corrected readings: hand-written ones
(`sources/own_readings.tsv`) in Arabic, French, German, Mandarin, Russian, Urdu and others, and repair rules for German.
Data that is used for training only, or that cannot be redistributed, is left out of the table. Sources and
licenses are in [NOTICE.md](NOTICE.md).

## Routing

Language codes are BCP 47: `en`, `pt-BR`, `zh-Hant`, `es-419`. `en-US` resolves to `en`, `ar-EG` to `ar`.

1. A language with a fine-tuned model (`en`, `ru`, `ar`) goes to it.
2. Any other language of a group goes to the group's model.
3. A language only the fallback model was trained on goes to the fallback.
4. Any other language is read by the fallback from the spelling alone, as `und`, and the result has
   `approximate=True`. Treat it as a rough guess: on ten languages kept out of training in an earlier version of the
   same size, 19% of words had every phoneme right and the phoneme error rate was 41%.

Some codes raise `UnsupportedLanguageError` instead: an unknown variant of a language that has a model (`en-AU`: use
`en`), a language written in Chinese characters without a model (`nan`), and names that are not codes (`english`).

```python
r = g.phonemize('Sugeng enjing', 'jv')  # Javanese: not trained on
r.lang, r.approximate                   # ('und', True)
g.supports('jv')                        # False
zerzabar.G2P(fallback=False)            # raise instead of guessing
```

## Output

`phonemize(text, lang)` and `phonemize_words(words, lang)` return a `zerzabar.Result`. For `"hello world"`:

```
words      hello               world
ipa        hɛɫˈoʊ              wɝɫd

phonemes   h   ɛ   ɫ   o   ʊ   w   ɝ   ɫ   d
stress     0   0   0   1   0   0   0   0   0
length     0   0   0   0   0   0   0   0   0
tone       0   0   0   0   0   0   0   0   0
word_num   0   0   0   0   0   1   1   1   1
```

| field | one per | content |
|---|---|---|
| `words` | word | the words, as given or as the text was split |
| `ipa` | word | IPA string; numbers keep a space between their spoken words |
| `source` | word | where the reading came from (table above) |
| `phonemes` | phoneme | the language group's tokens: IPA segments such as `t͡ʃ`, `pʰ`, `ẽ` |
| `stress` | phoneme | 0 none, 1 primary, 2 secondary |
| `length` | phoneme | 0 short, 1 half-long, 2 long |
| `tone` | phoneme | index into `zerzabar.ipa.TONE_VOCAB` (22 entries, 0 = no tone) |
| `word_num` | phoneme | which word the phoneme belongs to |
| `gold_ph_count` | phoneme | how many gold tokens the phoneme became |
| `gold_ph`, `gold_phg` | gold token | index into the [shared inventory](docs/gold-inventory.md), and its phoneme class |
| `gold_unmapped` | – | phonemes with no gold token |
| `lang`, `group`, `model` | – | the language and the model that read it |
| `approximate` | – | True if the language has no model and the fallback model guessed |
| `tonal` | – | True if the language's dictionary has tones. If False, `tone` says nothing: mask it in training |
| `needs_word_segmentation`, `word_segmenter` | – | how the text was split |
| `n_tones`, `n_stresses`, `n_lengths`, `n_gold_ph`, `n_gold_phg` | – | the size of each index space |

`r.to_dict()` gives a plain dict for JSON, and `r.check()` raises if the layers are not aligned.

`zerzabar.ipa.decompose_ipa` reads any IPA string into the same layers, and every `ipa` string ZerZabar writes reads
back to exactly its layers.

## API

```python
import zerzabar

g = zerzabar.G2P()                        # models from the Hugging Face Hub, latest
g = zerzabar.G2P(revision='v0.1.3')       # a tagged revision of the Hub repo
g = zerzabar.G2P(models_dir='/data/zz')   # a local copy (offline); or set $ZERZABAR_MODELS
g = zerzabar.G2P(device='cuda:1')         # see Device above; default 'auto'
g = zerzabar.G2P(hf_token='hf_...')       # a Hub read token: higher rate limit, no Hub warning
g = zerzabar.G2P(offline=True)            # the Hub cache only, never the network

g.phonemize('hello world', 'en')          # text -> Result
g.phonemize_words(['hello'], 'en')        # words you split yourself -> Result
g.ipa('hello', 'en')                      # 'hɛɫˈoʊ'
g.ipa(['hello', 'world'], 'en')           # ['hɛɫˈoʊ', 'wɝɫd']
g.split('東京に行きます', 'ja')             # the words phonemize would use
g.prefetch(words, 'en')                   # read many words in one batch; later calls hit the cache

g.langs                                   # every supported code
g.supports('sw')                          # True
```

Readings are cached per language, word and options (500,000 by default, least recently used dropped):
`G2P(cache_size=...)`, `g.cache_clear()`.

## Pins

A pin fixes the reading of a word in one language, ahead of everything else. It can use only sounds the language's
model has; anything else is refused with the reason.

```python
g.pin('en', 'Islington', 'ˈɪzlɪŋtən')
g.unpin('en', 'Islington')
g = zerzabar.G2P(pins=['my_pins.tsv'])
```

A pin file is UTF-8, tab-separated, `#` starts a comment:

```
# lang  word        ipa
en      nvidia      ɛnˈvɪdiə
en      GIF         ˈɡɪf          # with capitals: matches "GIF" only, not "gif"
en      route       ˈɹut
en      route       ˈɹaʊt         # a second line adds a variant; the first is used
```

`python -m zerzabar.pins MODEL.pt my_pins.tsv` checks a file against a model.

## Model files

Models live on the Hugging Face Hub at [Tabahi/ZerZabar](https://huggingface.co/Tabahi/ZerZabar). `G2P()` fetches
`manifest.json`, which says which file reads which language, then each model on first use.

One `.pt` file holds the weights, the vocabulary and the dictionary. Weights are stored as float16 and run as float32.
Files are 3–100 MB; all 13 together are 530 MB.

A local models folder has the same layout as the Hub repo: one subfolder per group, and the manifest
(`python -m zerzabar.models DIR --write` makes one).

### Offline and Hub tokens

`G2P(models_dir=...)` or `$ZERZABAR_MODELS` needs no Hub at all. Using the Hub cache instead:

```python
g = zerzabar.G2P(offline=True)            # every Hub file from the cache ($HF_HOME) only
```

Nothing is fetched, and a file that is not cached raises `FileNotFoundError` naming it. This covers the models and,
with `heteronyms_auto=True`, its language model too. Warm the cache with one online run first.

The Hub's rate limit for callers who send no token is low, and it answers them with
`Warning: You are sending unauthenticated requests to the HF Hub`. A read token (free, from
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) raises the limit and stops the warning:

```python
g = zerzabar.G2P(hf_token='hf_...')       # or export HF_TOKEN=hf_...
```

`offline=True` silences it as well, since it makes no request.

### Checking a language without loading anything

`supports()`, `resolve()`, `langs` and `lang_info()` only need the manifest. `zerzabar.Languages` has those methods and
nothing else: it reads no model file and does not import torch, so it starts in milliseconds.

```python
from zerzabar import Languages

L = Languages()                           # same arguments: models_dir, revision, fallback, offline, hf_token
L.supports('pt-BR')                       # True
L.resolve('en-US')                        # 'en'
L.langs                                   # every supported code
```

`G2P` is a `Languages`, so a G2P instance answers all of these too — use `Languages` when there is no text to read.

## Transcript files

`zerzabar.srt.phonemize_srt(g, 'clip.srt.json', 'clip.gs.json')` reads a Whisper or stable-ts transcript and writes the
output layers per segment. A segment may carry `trim: [leading, trailing]` silence in seconds; above 0.25 s / 0.30 s a
`SIL` token is added at that edge. `g2p_task.py` runs this over a whole corpus.
