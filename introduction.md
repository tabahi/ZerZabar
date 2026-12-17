# How ZerZabar works

## Text to words

- **Spaced scripts** are split at spaces and punctuation. Apostrophes and hyphens belong to a word only inside it:
  `'don't'` gives *don't*, and French and Italian *l'homme*, *dell'anno* stay whole.
- **Unspaced scripts** are split with a segmenter: pythainlp (Thai), fugashi with UniDic (Japanese), pycantonese
  (Cantonese), khmer-nltk (Khmer), pyidaungsu (Burmese), and longest match on the dictionary (Mandarin). Japanese words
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
| `lexicon` | the dictionary in the model file (the first variant if it lists several) |
| `possessive` | word's / words': the word, plus s, z or ɪz (English) |
| `compound` | a hyphenated word not in the dictionary whose parts are: two-year |
| `model` | the neural network |
| `number` | digits read out in words, then each word as above: 1984, 3,5, 21st |
| `context` | a one-letter Slavic preposition voiced or devoiced by the next word: Russian *к дому* `ɡ`, *в школе* `f` |

`context` needs the next word, so it applies in `phonemize` and `phonemize_words`, not in `ipa`.

The dictionary, the word rules and pins can each be switched off per call:

```python
g.phonemize(text, 'en', dictionary=False)        # the network alone
g.phonemize(text, 'en', rules=False, pins=False)
```

## The neural model

Words that no rule or dictionary knows are read by a small character-level Transformer, one per
[language group](docs/lang-groups.md). How it is built and run: [docs/model.md](docs/model.md).

## The dictionary

Every model file carries the pronunciation dictionary of its languages as a lookup table, so there is nothing else to
download. Data that is used for training only, or that cannot be redistributed, is left out of the table. Sources and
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
| `tonal`, `needs_word_segmentation`, `word_segmenter` | – | about the language and how its text was split |
| `n_tones`, `n_stresses`, `n_lengths`, `n_gold_ph`, `n_gold_phg` | – | the size of each index space |

`r.to_dict()` gives a plain dict for JSON, and `r.check()` raises if the layers are not aligned.

`zerzabar.ipa.decompose_ipa` reads any IPA string into the same layers, and every `ipa` string ZerZabar writes reads
back to exactly its layers.

## API

```python
import zerzabar

g = zerzabar.G2P()                        # models from the Hugging Face Hub, latest
g = zerzabar.G2P(revision='v0.1.0')       # a tagged revision of the Hub repo
g = zerzabar.G2P(models_dir='/data/zz')   # a local copy (offline); or set $ZERZABAR_MODELS
g = zerzabar.G2P(device='cuda')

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

## Transcript files

`zerzabar.srt.phonemize_srt(g, 'clip.srt.json', 'clip.gs.json')` reads a Whisper or stable-ts transcript and writes the
output layers per segment. A segment may carry `trim: [leading, trailing]` silence in seconds; above 0.25 s / 0.30 s a
`SIL` token is added at that edge. `g2p_task.py` runs this over a whole corpus.
