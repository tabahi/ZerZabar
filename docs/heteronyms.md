# Heteronyms: manual and automatic mode

A *heteronym* is one spelling with two or more readings: English *read* (`ɹˈid`, `ɹˈɛd`), Russian *замок* (`zamək` castle, `zɐmok`
lock), Mandarin 都 (`doʊ˥˥` all, `du˥˥` capital). ZerZabar has a table of them for English, French, Urdu, Mandarin (both scripts) and
Russian. The two modes differ in who picks the reading:

- **Manual** (the default): each heteronym gets its usual reading, and you mark the exceptions with `word^N`.
- **Automatic** (`heteronyms_auto=True`): a small language model reads the sentence and picks. You can still overrule it.

```python
import zerzabar
manual = zerzabar.G2P()
auto = zerzabar.G2P(heteronyms_auto=True)        # pip install "ZerZabar[auto]"
```

| | manual | automatic |
|---|---|---|
| *I read the book yesterday* | `ɹˈid` (wrong) | `ɹˈɛd` |
| *Les poules couvent leurs œufs* | `kuvɑ̃` (wrong: the convent) | `kuv` |
| *Он отошёл от окна* | `oknə` (wrong: windows) | `ɐkna` |
| 国王决定迁都到南方 | `doʊ˥˥` (wrong: all) | `du˥˥` |
| *They record a new record* | `ɹɪkˈɔɹd`, `ɹˈɛkɝd` | the same |
| extra packages | none | `transformers` |
| download at the first heteronym | none | 1.5 GB; 4 GB for Urdu and Russian |
| time per heteronym on a CPU | almost none | about 0.2 s; 0.4 s for Urdu and Russian |
| memory on a CPU | almost none | 3 GB; 8 GB for Urdu and Russian |
| warns about a guess | yes | no |

## Manual mode

A heteronym gets the first of these that applies:

1. **Your choice.** `word^N` or `[[ipa]]` in the text, or a pin.
2. **A rule on the neighbouring words**, for two languages:
   - English: *use*, *close*, *house* and similar words (s or z), and noun / verb pairs such as *record* and *estimate*. *I will use it*
     gives `jˈuz`. Where the neighbours do not settle a noun / verb pair, the next step decides.
   - Mandarin: a character named by a word that has it, as in 银行的行, is read as in that word.
3. **The usual reading** from the table.

To pick another reading, list them and count from 1:

```python
manual.variants('lead', 'en')                                   # ['ɫˈid', 'ɫˈɛd']
manual.phonemize('He will lead the lead^2 team', 'en').ipa      # lead ɫˈid, lead^2 ɫˈɛd
manual.phonemize('Он повесил на дверь замок^2', 'ru').ipa[-1]   # 'zɐmok'
```

The first time a word gets its usual reading, a `HeteronymWarning` names the others (`read^2 ɹˈɛd`). Turn it off with
`heteronyms_warn=False`.

## Automatic mode

Only the last steps change:

1. **Your choice**, as above. It always wins.
2. **The rules for English s / z words and for named Mandarin characters**, as above.
3. **The sentence.** Qwen3-0.6B (Qwen3-1.7B for Urdu and Russian) reads the text around the word. It writes nothing: ZerZabar takes the
   model's vector for the word, and a small classifier that comes with the package turns it into one of the readings in the table. So it
   can pick the wrong reading, but never make one up. It decides the English noun / verb pairs too.
   For Urdu, 736 more words are decided the same way. They are not in the hand-made table: Hindi writes the short vowels that Urdu
   leaves out (खिलते *khilte*, खुलते *khulte*, both کھلتے), so Hindi sentences rewritten in Urdu letters show which readings a word has and
   when each is meant. The forms of a verb learn together. On held-out Hindi sentences 87% of the choices are right, against 72% for the usual
   reading. A rare reading is still missed about three times in ten, and more often where Hindi text has few examples: پھول کھلیں can still come out
   as *khulẽ*. اس, ان and their forms (*is / us*) keep the usual reading, since the text rarely settles them. Manual mode does not
   report or warn about these words.
4. **The usual reading**, for a few words that the classifiers do not read better than that: English *subordinates*, French *évident*,
   Russian *муку*. (The noun / verb rule is tried first for *subordinates*.)

The model is loaded at the first heteronym it is asked about, on the GPU if there is one. Text without heteronyms never loads it.

## In both modes

- A word on its own has no sentence, so it gets its usual reading: `ipa('read', 'en')`.
- `rules=False` switches off the rules, the classifiers and the usual readings: a word gets the first reading of the dictionary.
- An all-caps word is not treated as a heteronym.
- Languages without a table are not affected.
- Each option can be set for one call: `manual.phonemize(text, 'en', heteronyms_auto=True)`.

`r.heteronyms` lists the heteronyms found, and `by` says what decided:

```python
auto.phonemize('I read the book yesterday', 'en').heteronyms
# [{'word_num': 1, 'word': 'read', 'reading': 2, 'readings': ['ɹˈid', 'ɹˈɛd'], 'by': 'context'}]
```

| `by` | decided by |
|---|---|
| `marker` | your `word^N` |
| `context` | a rule or the classifiers |
| `default` | nothing: it is the usual reading, so worth a check |

## Which one to use

- **Manual** for short or fixed texts that you can check, for small machines, and where the same input must not depend on a language model.
- **Automatic** for long or unseen text.

Heteronyms read right in hand-written test sentences. They are full of rare readings, so ordinary text does better, above all in manual mode:

| | English | French | Urdu | Mandarin | traditional | Russian |
|---|---|---|---|---|---|---|
| manual, nothing marked | 83% | 51% | 50% | 53% | 53% | 50% |
| automatic | 99% | 94% | 94% | 99% | 99% | 98% |

English does better in manual mode because of its rules. On 1,039 real English sentences with noun / verb pairs, manual mode was right in 93% and
automatic in 98%. On real Russian and Mandarin sentences chosen to have many rare readings, automatic was right in about 92%. Its usual
mistake in Mandarin is a rare reading where the common one is meant. Sentences outside English were not checked by native readers.

More: [Introduction](../introduction.md#heteronyms) for the words covered and how the classifiers were trained.
