# The neural model

The network reads the words that the dictionary and the word rules don't know. For everything around it (word
splitting, the dictionary, routing, the API), see the [introduction](../introduction.md).

It is a character-level Transformer encoder-decoder with an auxiliary CTC head, trained once per
[language group](lang-groups.md). The code is one file: [`zerzabar/g2p_model.py`](../zerzabar/g2p_model.py).

```
 <lang:fa> <src:dict>  ک  ت  ا  ب                 input ids: language, source, characters
            │
     embedding + sinusoidal positions
            │
  ┌─────────▼─────────┐
  │      encoder      │  4 layers, self-attention
  └────┬─────────┬────┘
       │         │
       │         └──────────►  CTC head            3 frames per input position
       │ cross-attention                           → tokens in one parallel pass
  ┌────▼──────────────┐
  │      decoder      │  3 layers, causal
  └────────┬──────────┘
           ▼
  k  e  t  ˈ  ɒ  ː  b  <eos>                        output ids: phonemes and marks, one per step
           │
     split into layers
           ▼
  phonemes  k  e  t  ɒ  b
  stress    0  0  0  1  0
  length    0  0  0  2  0
  tone      0  0  0  0  0
```

## Input

One word at a time, with no sentence context (the runtime picks between a heteronym's dictionary readings outside
the network: `zerzabar/heteronyms.py`). A word is normalized (lowercase, NFC, script-specific letter variants)
and encoded as:

1. a **language tag**, such as `<lang:fa>`. Languages in a group share all weights, and the tag is the only thing that
   tells the model whether to read a word as Persian or as Urdu.
2. a **source tag**, `<src:dict>` or `<src:espeak>`. Some training words are labelled by eSpeak NG, whose conventions
   differ slightly from the dictionaries'. The tag lets the model learn both without mixing them. At inference each
   language has a fixed tag (almost always `dict`).
3. the **characters** of the word, one id each. Characters too rare in training to have an id become `<unk>`.

## Output

A single sequence that carries all four layers. Phonemes are the group's tokens; stress, length and tone are tokens
of their own, placed around the phoneme they belong to:

```
[ˈ or ˌ]   phoneme   [ː or ˑ]   [tone]
 stress               length
```

So `ˈɒː` is three output tokens: `ˈ`, `ɒ`, `ː`. This keeps the output vocabulary small (a phoneme doesn't need a
separate token for each stress, length and tone it can have) while one decoder predicts everything jointly. After
decoding, the sequence is split back into aligned `phonemes`, `stress`, `length` and `tone` arrays.

## Architecture

| part | details |
|---|---|
| embeddings | scaled by √d, initialised at std 1/√d; fixed sinusoidal positions |
| encoder | 4 pre-norm Transformer layers, GELU, feed-forward width 4·d |
| decoder | 3 pre-norm Transformer layers with causal self-attention and cross-attention to the encoder |
| output projection | linear, weights tied to the decoder's token embedding |
| CTC head | a linear layer turns each encoder position into 3 frames, then GELU, LayerNorm and a linear layer to the output vocabulary |
| dropout | 0.1 |
| maximum length | 256 positions |

Everything is plain `torch.nn`, with no custom ops.

## Sizes

All models share the architecture and differ in width and vocabulary.

| model | width (d) | heads | feed-forward | input ids | output ids | parameters |
|---|---:|---:|---:|---:|---:|---:|
| thai_khmer | 128 | 4 | 512 | 75 | 46 | 1.7M |
| vietnamese | 128 | 4 | 512 | 103 | 59 | 1.7M |
| japanese | 256 | 4 | 1024 | 5,483 | 31 | 7.9M |
| abjad, and its Arabic fine-tune | 384 | 6 | 1536 | 135 | 96 (the Arabic fine-tune: 93) | 14.8M |
| brahmic | 384 | 6 | 1536 | 178 | 99 | 14.8M |
| cyrillic, and its Russian fine-tune | 384 | 6 | 1536 | 106 | 130 | 14.8M |
| other_alphabetic | 384 | 6 | 1536 | 1,965 | 107 | 15.5M |
| cjk | 384 | 6 | 1536 | 26,131 | 66 | 24.7M |
| latin, and its English fine-tune | 512 | 8 | 2048 | 186 | 211 | 26.3M |
| fallback | 512 | 8 | 2048 | 3,906 | 293 | 28.3M |

The input vocabulary is mostly characters, which is why cjk is large at the same width as abjad. The fallback model
outputs the full [gold inventory](gold-inventory.md) instead of a group's subset.

## Training objective

Both heads are trained together:

```
loss = 0.7 · cross-entropy(decoder)  +  0.3 · CTC(encoder)
```

Cross-entropy uses teacher forcing and label smoothing 0.1. The CTC loss pushes the encoder to line characters up with
sounds, and gives a second decoder for free. CTC can emit at most one token per frame and the output is often longer
than the word (abjad scripts leave out most vowels), hence the 3 frames per input position.

Optimizer, schedule and data mixing are set per model in `training/cfg/`; see [training.md](training.md).

## Decoding

| decoder | how | use |
|---|---|---|
| `ar` (default) | autoregressive, greedy: one token per step until `<eos>` | the most accurate |
| `ctc` | one pass through the encoder; best token per frame, repeats merged, blanks removed | no decoding loop |

```python
g = zerzabar.G2P(decoder='ctc')
```

Words that need the network are batched together (256 per batch by default).

## Fine-tunes

English, Russian and Arabic have their own weights. A fine-tune has the same architecture and vocabulary as its group
model: training starts from the group model's weights and continues on that one language.

## Model file

A `.pt` file holds the config above, the vocabulary, the weights in float16 (converted to float32 on load) and the
dictionary of its languages. It is self-contained: `zerzabar.group_model.GroupModel.load(path)` needs nothing else.
