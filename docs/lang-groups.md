# Language groups

Writing systems differ too much for one small model to read them all well, and similar ones have a lot to teach each
other. So ZerZabar splits its main languages into groups, mostly by script, and trains one model per group. A model
is downloaded and loaded only when one of its languages is used.

You never pick a group yourself: pass a language code and `G2P` routes it.

| group | writing systems | languages | phoneme tokens | parameters |
|---|---|---|---:|---:|
| `latin` | Latin | Afrikaans `af`, Albanian `sq`, Aragonese `arg`, Azerbaijani `az`, Basque `eu`, Bosnian `bs`, Catalan `ca`, Czech `cs`, Danish `da`, Dutch `nl`, Egyptian (transliterated) `egy`, English `en`, Esperanto `eo`, Estonian `et`, Finnish `fi`, French `fr` `fr-CA`, Galician `gl`, German `de`, Hungarian `hu`, Icelandic `is`, Ido `io`, Indonesian `id`, Interlingua `ia`, Irish `ga`, Italian `it`, Latin `la` `la-eccl`, Lithuanian `lt`, Luxembourgish `lb`, Malay `ms`, Maltese `mt`, Māori `mi`, Middle English `enm`, Northern Sami `se`, Norwegian Bokmål `nb`, Old English `ang`, Papiamento `pap`, Polish `pl`, Portuguese `pt` `pt-BR`, Slovak `sk`, Slovenian `sl`, Spanish `es` `es-419` `es-MX`, Swahili `sw`, Swedish `sv`, Tagalog `tl`, Turkish `tr`, Turkmen `tk`, Uzbek `uz`, Welsh `cy` `cy-sw` | 208 | 26M |
| `cyrillic` | Cyrillic (and Latin for Serbo-Croatian) | Adyghe `ady`, Bashkir `ba`, Belarusian `be`, Bulgarian `bg`, Kazakh `kk`, Macedonian `mk`, Russian `ru`, Serbian `sr`, Serbo-Croatian `hbs` `hbs-Cyrl`, Tatar `tt`, Ukrainian `uk` | 127 | 15M |
| `abjad` | Arabic, Syriac | Arabic `ar`, Classical Syriac `syc`, Pashto `ps`, Persian `fa`, Sindhi `sd`, Urdu `ur`, Uyghur `ug` | 90 | 15M |
| `brahmic` | Devanagari, Odia, Tamil | Hindi `hi`, Odia `or`, Sanskrit `sa`, Tamil `ta` | 96 | 15M |
| `other_alphabetic` | Greek, Armenian, Georgian, Ethiopic, Hangul | Amharic `am`, Ancient Greek `grc`, Armenian `hy` `hy-west`, Georgian `ka`, Greek `el`, Korean `ko` | 104 | 16M |
| `cjk` | Han characters | Cantonese `yue`, Mandarin `zh` `zh-Hant` | 54 | 25M |
| `japanese` | Kana (kanji are converted to kana first) | Japanese `ja` | 28 | 8M |
| `thai_khmer` | Thai | Thai `th` (Khmer is read by the fallback model) | 38 | 1.7M |
| `vietnamese` | Latin with tone marks | Vietnamese `vi` `vi-c` `vi-s` | 45 | 1.7M |

Three languages also have a model of their own, fine-tuned from their group's: English, Russian and Arabic. They are
used automatically for `en`, `ru` and `ar`.

## The fallback model

161 more languages have a dictionary but no group model, among them Bengali, Burmese, Hebrew, Khmer, Romanian, Telugu
and Yiddish. One 28M model reads all of them, in whatever script they use. It also makes a rough guess at languages
it was never trained on. The full list, with accuracy, is in [ACCURACY.md](ACCURACY.md).

## Phoneme tokens

Each group has its own token list: the subset of the [gold inventory](gold-inventory.md) that its languages need.
That is what `Result.phonemes` contains, and `Result.gold_ph` gives the same phonemes as shared indices.

```python
from zerzabar import lang_group_inventory as LGI

LGI.lang_group_of('fa')   # 'abjad'
LGI.tokens('abjad')       # the group's token list
```
