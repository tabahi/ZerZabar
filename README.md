# ZerZabar (G2P)

**Text to phonemes, in 253 languages.**  It's a _hybrid_ (dictionary + neural) G2P phonemizer.

```python
import zerzabar

g = zerzabar.G2P()

g.ipa('hello', 'en')                             # 'hɛɫˈoʊ'
g.phonemize('Bonjour tout le monde', 'fr').ipa   # ['bɔ̃ʒuʁ', 'tu', 'lə', 'mɔ̃d']
g.phonemize('xin chào', 'vi').ipa                # ['sin˧˧', 'caw˧˨']
```

## Why ZerZabar

The existing tools, mainly espeak-ng, are good at English due to rules and dictionaries that were created after years of work by their contributors, but still struggle with new english words, slangs, or uncommon languages. ZerZabar combines dictionary with a neural model, so that new words and slangs, or mixed-language words can be predicted, while known words are looked up in reliable ditionaries.

- **Dictionary first.** Known words are read from real pronunciation dictionaries. A neural model reads the rest:
  names, rare words, new words.
- **Small and local.** One compact model per writing system (2–26M parameters), downloaded only when you use it. No
  GPU and no API.
- **Real text.** Numbers are read out, acronyms spelled, and Chinese, Japanese and Thai split into words.
- **Structured output.** Phonemes, stress, length and tone come as separate aligned arrays, ready for TTS, ASR or
  forced alignment.
- **One phoneme set for all languages.** Every phoneme maps to a shared inventory of 270 tokens, the one used by the
  [Bournemouth Forced Aligner](https://github.com/speech-industry/bournemouth-forced-aligner).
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
pip install ZerZabar[all]
```

`[all]` includes model download and the word segmenters. `pip install ZerZabar[hub]` is enough for languages written
with spaces.

**2. Phonemize**

Models are fetched from [Hugging Face](https://huggingface.co/Tabahi/ZerZabar) the first time you use a language.

```python
import zerzabar

g = zerzabar.G2P()                       # or G2P(device='cuda')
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
