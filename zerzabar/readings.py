"""heteronyms_auto: which reading of a heteronym its sentence wants, by small classifiers on a language model's vectors.

A small language model (Qwen3-0.6B, for Urdu and Russian Qwen3-1.7B; Apache 2.0) reads the sentence, up to a middle layer. It writes nothing: only its vector
at the heteronym is used, by a logistic regression that knows the readings of that word. The sentence is given twice
and the vector taken from the second copy, since the model reads left to right and would not see the words that follow.

The classifiers are in mappings/heteronyms_auto.npz (built by scripts/train_heteronyms.py), which also names the models,
their revision and layer. A model comes from the Hugging Face Hub at the first heteronym of its languages. Needs `pip install transformers`.
G2P passes its `hf_token` (a Hub read token) and `offline` (the cache only, never the network) on to that download.
"""
import json
import os
import threading
from collections import OrderedDict

import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mappings', 'heteronyms_auto.npz')
INSTALL = 'pip install "ZerZabar[auto]"'
WINDOW = 30                                         # words kept on each side of the heteronym
NO_SPACES = {'zh', 'zh-Hant'}                       # the model is shown the sentence as it is written


def prompt(lang, words, i, copies):
    """-> (the text the model reads, start and end of words[i] in its last copy)."""
    sep, start = '' if lang in NO_SPACES else ' ', max(0, i - WINDOW)
    left = ''.join(w + sep for w in words[start:i] if w)
    text = left + sep.join(w for w in words[i:i + WINDOW + 1] if w)
    if not start and len(text[:1].upper()) == 1:    # the classifiers were trained on sentences, which start with a capital
        text = text[:1].upper() + text[1:]
    at = (len(text) + 1) * (copies - 1) + len(left)
    return '\n'.join([text] * copies), at, at + len(words[i])


class WordVectors:
    """The language model, cut off after `layer` layers: text -> the vector of a word in it."""

    def __init__(self, model, layer, revision=None, device='cpu', hf_token=None, offline=False):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            from transformers.utils import logging
        except ImportError as e:
            raise ImportError(f'heteronyms_auto needs {e.name}: {INSTALL}') from None
        self._torch, self.device = torch, device
        hub = {'revision': revision, 'token': hf_token, 'local_files_only': bool(offline)}
        verbosity = logging.get_verbosity()
        logging.set_verbosity_error()               # it lists the layers left out
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model, **hub)
            # bfloat16 on CUDA only: slow on many CPUs, missing on some Macs. Hidden state `layer` is the output of `layer` layers.
            self.model = AutoModel.from_pretrained(
                model, num_hidden_layers=layer, **hub,
                torch_dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float32).to(device).eval()
        except OSError as e:
            if not offline:
                raise
            raise FileNotFoundError(
                f'offline=True and the heteronyms_auto model {model} is not in the Hub cache ($HF_HOME): '
                f'load it once online, or use heteronyms_auto=False') from e
        finally:
            logging.set_verbosity(verbosity)
        self.model.norm = torch.nn.Identity()       # the raw state, not the one normalized for the last layer

    def __call__(self, items):
        """[(text, start, end)] -> float32 [len(items), D]: the state at the last token of each span."""
        torch = self._torch
        texts = list(dict.fromkeys(t for t, _, _ in items))
        enc = self.tokenizer(texts, return_offsets_mapping=True, return_tensors='pt', padding=True, padding_side='right')
        offsets = enc.pop('offset_mapping').tolist()
        with torch.inference_mode():
            states = self.model(**{k: v.to(self.device) for k, v in enc.items()}, use_cache=False).last_hidden_state
        where = {t: k for k, t in enumerate(texts)}
        rows = [where[t] for t, _, _ in items]
        last = [max(j for j, (a, b) in enumerate(offsets[r]) if b > a and a < end and b > start)
                for r, (_, start, end) in zip(rows, items)]
        return states[rows, last].float().cpu().numpy()


class ReadingPicker:
    """The classifiers. pick() -> the IPA of the reading the sentence wants."""

    def __init__(self, path=None, device='cpu', hf_token=None, offline=False):
        self.hf_token, self.offline = hf_token, bool(offline)
        with np.load(path or PATH) as f:
            self.meta = json.loads(str(f['meta']))
            # one set per language model: a language uses the one that reads it well
            self.weights = [f[f'weights{k}'].astype(np.float32) * f[f'scale{k}'][:, None] for k in range(len(self.meta['encoders']))]
            self.bias = [f[f'bias{k}'] for k in range(len(self.meta['encoders']))]
        self.words = self.meta['words']             # lang -> word -> [first row, the IPA of each reading]
        self.device = device
        self._vectors = {}                          # number of the language model -> WordVectors, loaded at its first question
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def knows(self, lang, norm):
        return norm in self.words.get(lang, ())

    def pick(self, lang, words, i, norm):
        """The reading of the heteronym words[i] (norm: as in the table), or None for a word it does not know."""
        if not self.knows(lang, norm):
            return None
        k = self.meta['uses'][lang]
        e = self.meta['encoders'][k]
        key = (k, *prompt(lang, words, i, e['copies']))
        with self._lock:
            x = self._cache.get(key)
            if x is None:
                if k not in self._vectors:
                    self._vectors[k] = WordVectors(e['model'], e['layer'], e['revision'], self.device,
                                                   self.hf_token, self.offline)
                x = self._cache[key] = self._vectors[k]([key[1:]])[0]
                if len(self._cache) > 10_000:
                    self._cache.popitem(last=False)
        return self.choose(lang, norm, x)

    def choose(self, lang, norm, x):
        """The reading of a known word from its vector."""
        k, (first, ipas) = self.meta['uses'][lang], self.words[lang][norm]
        rows = slice(first, first + len(ipas) - 1)
        scores = self.weights[k][rows] @ x + self.bias[k][rows]       # of each other reading, against the first
        best = int(scores.argmax())
        return ipas[best + 1] if scores[best] > 0 else ipas[0]
