# ZerZabar (G2P)

**Text to phonemes, in 253 languages.** It's a _hybrid_ (dictionary + neural) G2P phonemizer.

```python
import zerzabar

g = zerzabar.G2P()

g.ipa('hello', 'en')                             # 'hɛɫˈoʊ'
g.phonemize('Bonjour tout le monde', 'fr').ipa   # ['bɔ̃ʒuʁ', 'tu', 'lə', 'mɔ̃d']
g.phonemize('xin chào', 'vi').ipa                # ['sin˧˧', 'caw˧˨']
```

## Why ZerZabar

The existing tools, mainly espeak-ng, are good at English thanks to rules and dictionaries built over years of work by their contributors, but still struggle with new English words, slang, and less common languages. ZerZabar combines dictionaries with a neural model: known words are looked up, and new words, slang and mixed-language words are predicted.

- **Dictionary first.** Known words are read from real pronunciation dictionaries. A neural model reads the rest:
  names, rare words, new words.
- **Small and local.** One compact model per writing system (2–26M parameters), downloaded only when you use it. No
  API, and no GPU needed.
- **Real text.** Numbers are read out, acronyms spelled, and Chinese, Japanese and Thai split into words.
- **Structured output.** Phonemes, stress, length and tone come as separate aligned arrays, ready for TTS, ASR or
  forced alignment.
- **One phoneme set for all languages.** Every phoneme maps to a shared inventory of 270 tokens, the one used by the
  [Bournemouth Forced Aligner](https://github.com/speech-industry/bournemouth-forced-aligner).
- **Heteronyms.** *I read* or *I have read*: a language model can choose from the sentence, in English, French, Urdu,
  Mandarin and Russian.
- **You have the last word.** Pin the pronunciation of any word, and it is used before anything else.

## Languages

| | languages |
|---|---|
| Latin script | English, Spanish, French, German, Portuguese, Italian, Dutch, Polish, Turkish, Swedish, Indonesian, Swahili and 36 more |
| Cyrillic | Russian, Ukrainian, Belarusian, Bulgarian, Serbian, Macedonian, Kazakh, Tatar, Bashkir, Adyghe |
| Arabic and Syriac scripts | Arabic, Persian, Urdu, Pashto, Sindhi, Uyghur, Classical Syriac |
| Indic | Hindi, Tamil, Odia, Sanskrit |
| East and Southeast Asian | Mandarin, Cantonese, Japanese, Korean, Thai, Vietnamese |
| Other scripts | Greek, Ancient Greek, Armenian, Georgian, Amharic |
| And 161 more | Romanian, Bengali, Hebrew, Burmese, Khmer, Telugu, Marathi, Nepali, Hausa, Zulu, Yiddish ... |

Any other language gets an approximate reading, flagged as such. See
[language groups](https://github.com/tabahi/zerzabar/blob/main/docs/lang-groups.md) for the codes and
[accuracy](https://github.com/tabahi/zerzabar/blob/main/docs/ACCURACY.md) for scores per language.

## Getting started

**1. Install**

```sh
pip install "ZerZabar[all]"
```

`[all]` includes model download and the word segmenters. `pip install "ZerZabar[hub]"` is enough for languages written
with spaces.

**2. Phonemize**

Models are fetched from [Hugging Face](https://huggingface.co/Tabahi/ZerZabar) the first time you use a language.

```python
import zerzabar

g = zerzabar.G2P()                       # on the GPU if there is one; see Device below
r = g.phonemize("The NHS's two-year plan costs 1984 pounds.", 'en')

r.words      # ['The', "NHS's", 'two-year', 'plan', 'costs', '1984', 'pounds']
r.ipa        # ['ðə', 'ˈɛnˈeɪtʃˈɛsɪz', 'tˈujˈɪɹ', 'pɫˈæn', 'kˈɑsts', 'nˈaɪntˈin ˈeɪti fˈɔɹ', 'pˈaʊnz']
r.source     # ['lexicon', 'spelled', 'compound', 'lexicon', 'lexicon', 'number', 'lexicon']

r.phonemes   # ['ð', 'ə', 'ɛ', 'n', 'e', 'ɪ', 't', 'ʃ', ...]   one entry per phoneme
r.stress     # [0, 0, 1, 0, 1, 0, 0, 0, ...]                  same length
r.word_num   # [0, 0, 1, 1, 1, 1, 1, 1, ...]                  which word each belongs to
```

**3. Fix a word, if you need to**

```python
g.pin('en', 'Islington', 'ˈɪzlɪŋtən')
```

## Device

One setting decides where every model runs:

```python
zerzabar.G2P()                        # device='auto': the GPU (CUDA, else Apple's MPS) if there is one, else the CPU
zerzabar.G2P(device='cpu')
zerzabar.G2P(device='cuda:1')         # one GPU of several
```

## Choosing a pronunciation

Many words have more than one reading. `g.variants` lists them, and `word^N` picks the Nth, counting from 1: `^1`, `^2`,
`^3` and so on, as far as the list goes.

```python
g.variants('pecan', 'en')           # ['pɪkˈæn', 'pˈikˌɑn', 'pəkˈɑn']
g.ipa('pecan^1', 'en')              # 'pɪkˈæn'
g.ipa('pecan^2', 'en')              # 'pˈikˌɑn'
g.ipa('pecan^3', 'en')              # 'pəkˈɑn'
g.ipa('lead^2', 'en')               # 'ɫˈɛd', the metal
g.phonemize('I read^2 it', 'en').ipa    # ['ˈaɪ', 'ɹˈɛd', 'ˈɪt']
```

To give the sounds yourself, write them in `[[ ]]`: `g.ipa('[[ˈɡɪf]]', 'en')` is `'ɡˈɪf'`.

## Heteronyms

Some words are spelled alike and said differently by meaning: *read*, *record*, *lead*. By default they get their usual
reading, and a warning says which others there are. German *Weg* (way) and *weg* (away) are told apart by the capital
letter, and English words that end in s as a noun and z as a verb (*the use*, *we use*; *house*, *close*, *excuse*, *abuse*)
by the words around them. Nouns and verbs like *record*, *subject* and *estimate* are read by the words around them where those
settle it.

**Experimental: Automatic (English, French, Urdu, Mandarin and Russian).** A language model can choose from the sentence instead:

```sh
pip install "ZerZabar[all]"
pip install llama-cpp-python huggingface_hub --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```



```python
g = zerzabar.G2P(heteronyms_auto=True) # default: heteronyms_auto=False
g.phonemize('We stayed inside and read books all afternoon.', 'en').ipa[4]    # 'ɹˈɛd'
g.phonemize('I like to read books.', 'en').ipa[3]                             # 'ɹˈid'
g.phonemize('Les poules couvent leurs œufs.', 'fr').ipa[2]                  # 'kuv', not the convent
```

The first use downloads [the model](https://huggingface.co/Tabahi/Qwen3.5-4B-Q6_K-quantized) (Qwen3.5-4B, 3.5 GB). It
needs about 5 GB of memory and takes a few seconds per heteronym on a CPU, much less on a GPU, so it is off by default.
It can be wrong, and `^N` always wins. See
[Introduction](https://github.com/tabahi/zerzabar/blob/main/introduction.md#heteronyms) for the words covered and the
scores per language.

The second install line gets a ready-built CPU package. For an NVIDIA GPU, use the index that matches your CUDA version
instead (`cu124`, `cu132`, ...):

```sh
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu132
```

Without an extra index, pip compiles the package and needs a C++ compiler. See
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python) if a ready-built one does not run on your machine.

**Future upgrades:** This LLM based `heteronyms_auto=True` feature is planned to be removed by v0.2.0. This will be replaced by a simpler LLM-feature classifiers for a few chosen languages, and it won't require complicated setups as it does now. For now, treat it as an experimental feature.

## Marking stress, length and tone

Put `!` before a letter to stress it, or `~` after a letter to lengthen it. This works in English, French, Spanish,
German, Russian, Arabic and Urdu:

```python
g.ipa('re!cord', 'en')              # 'ɹɛˈkɝd'     (plain: 'ɹˈɛkɝd')
g.ipa('mai!son', 'fr')              # 'mɛˈzɔ̃'       (plain: 'mɛzɔ̃')
g.ipa('cas!a', 'es')                # 'kasˈa'       (plain: 'kasa')
g.ipa('bau~en', 'de')               # 'bˈaːoən'     (plain: 'bˈaoən')
g.ipa('молок!о', 'ru')              # 'məɫɐkˈo'     (plain: 'məɫɐko')
g.ipa('ك!تب', 'ar')                 # 'katˈaba'     (plain: 'kataba')
g.ipa('ک!تاب', 'ur')                # 'kɪˈtaːb'     (plain: 'kɪtˈaːb')
```

In tonal languages, `=N` after a letter sets the tone of its syllable:

```python
g.ipa('妈=214', 'zh')               # 'ma˨˩˦'       (plain: 'ma˥˥')
g.ipa('ma=35', 'vi')                # 'ma˧˥'        (plain: 'ma˧˧')
```

The marks change `r.stress`, `r.length` and `r.tone` too. See
[Introduction](https://github.com/tabahi/zerzabar/blob/main/introduction.md) for the rules.

## Documentation

- [Introduction](https://github.com/tabahi/zerzabar/blob/main/introduction.md): how it works, the output format, the API, pins
- [Neural model](https://github.com/tabahi/zerzabar/blob/main/docs/model.md): architecture, encoding, sizes, decoding
- [Language groups](https://github.com/tabahi/zerzabar/blob/main/docs/lang-groups.md): which model reads which language
- [Gold inventory](https://github.com/tabahi/zerzabar/blob/main/docs/gold-inventory.md): all 270 phoneme tokens
- [Accuracy](https://github.com/tabahi/zerzabar/blob/main/docs/ACCURACY.md): test scores for every language
- [Training](https://github.com/tabahi/zerzabar/blob/main/docs/training.md): retrain or fine-tune a model

## License

The code and the model weights are [GPL-3.0](https://github.com/tabahi/zerzabar/blob/main/LICENSE). The pronunciation
dictionaries keep the licenses of their sources. See [NOTICE.md](https://github.com/tabahi/zerzabar/blob/main/NOTICE.md)
for sources, licenses and attributions.
