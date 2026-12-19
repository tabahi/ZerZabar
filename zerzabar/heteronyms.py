"""Heteronyms: words spelled alike and read differently (record, live, object, read, lead).

The dictionary lists every reading of such a word, in no useful order. The table `mappings/heteronyms.tsv` (lang,
word, sense, ipa), built by scripts/build_heteronyms.py from eSpeak NG's English rules (GPL-3.0-or-later; see
NOTICE.md), says which words these are, and which reading is the usual one. That default is what a heteronym gets:
you pick another with word^2 in the text.

With heteronyms_auto=True a language model picks the reading from the sentence instead (English only so far). The
model (Qwen3.5-4B, quantized; 3.5 GB) is downloaded on first use and run by llama-cpp-python:

    pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

It is asked about the meaning, never about sounds: the sentence with the word in [brackets] and a description of two
readings, answer A or B. It is asked twice, the readings swapped, so that a liking for one letter cancels out. It runs
only for a heteronym with words around it, never on a pinned word.

    python -m zerzabar.heteronyms MODEL.pt          # check the table against a model's lexicon
"""
import atexit
import math
import os
import sys
import threading
import warnings

from . import text_normalization as TN

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mappings', 'heteronyms.tsv')
# the language model of heteronyms_auto: a pinned file, so that a change on the Hub cannot change readings
LM_REPO = 'Tabahi/Qwen3.5-4B-Q6_K-quantized'
LM_FILE = 'Qwen3.5-4B-Q6_K.gguf'
LM_REVISION = 'b6e7ca2edf3df3f3fcf0cf107479397748a2cf1a'
LM_LANGS = {'en': 'English'}                       # the languages the model was tested on
WINDOW = 30                                        # words kept on each side of the heteronym
INSTALL = ('pip install llama-cpp-python huggingface_hub '
           '--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu')

# what each sense of the table means, as the model is told
SENSES = {'noun': 'a noun or an adjective', 'verb': 'a verb', 'past': 'a past tense or past participle'}
_PRESENT = 'present tense or base form of "read" (sounds like "reed")'
WORD_SENSES = {
    'read': {'noun': _PRESENT, 'verb': _PRESENT, 'past': 'past tense or past participle of "read" (sounds like "red")'},
    'wound': {'noun': 'an injury, or to injure', 'verb': 'an injury, or to injure',
              'past': 'past tense of "wind" (to coil or turn)'},
    'dove': {'noun': 'the bird', 'verb': 'past tense of "dive"', 'past': 'past tense of "dive"'},
    'content': {'noun': 'what something contains (a noun)', 'past': 'satisfied, happy (an adjective)'},
    'lead': {'default': 'to guide, or being in front', 'metal': 'the metal'},
    'bass': {'default': 'low musical sound or instrument', 'fish': 'the fish'},
    'tear': {'default': 'to rip, or a rip', 'cry': 'a drop from a crying eye'},
    'tears': {'default': 'rips', 'cry': 'drops from crying eyes'},
    'minute': {'default': 'sixty seconds', 'tiny': 'extremely small'},
    'polish': {'default': 'to make shiny, or a shining substance', 'nation': 'from Poland'},
    'sow': {'default': 'to plant seeds', 'pig': 'a female pig'},
    'bow': {'default': "a knot, a ribbon or an archer's weapon", 'bend': 'to bend forward, or the front of a ship'},
}


def _torch_has_gpu():
    """A CUDA or MPS device, as torch sees it."""
    try:
        return resolve_device('auto') != 'cpu'
    except ImportError:
        return False


def resolve_device(device):
    """'auto' -> 'cuda', 'mps' or 'cpu', what torch finds first; any other device as given."""
    if str(device) != 'auto':
        return str(device)
    import torch
    mps = getattr(torch.backends, 'mps', None)
    return 'cuda' if torch.cuda.is_available() else 'mps' if mps and mps.is_available() else 'cpu'


class LanguageModel:
    """Asks the model which of two readings a word has in its sentence."""

    def __init__(self, path=None, device='auto'):
        """device: 'auto' = the GPU (CUDA, or Metal/MPS on a Mac) if llama.cpp can use one, else the CPU; 'cpu' =
        the CPU only; 'cuda', 'cuda:1' or 'mps' = that GPU."""
        try:
            import llama_cpp
            if path is None:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(LM_REPO, LM_FILE, revision=LM_REVISION)
        except ImportError as e:
            raise ImportError(f'heteronyms_auto needs {e.name}: {INSTALL}') from None
        self._cpp = llama_cpp
        self.llm, self.device = self._load(path, device)
        atexit.register(self.llm.close)    # left to the garbage collector at exit, llama-cpp-python prints a traceback
        self.a, self.b = (self.llm.tokenize(c, add_bos=False)[0] for c in (b'A', b'B'))
        self._lock = threading.Lock()                # one context: one question at a time
        self._cache = {}

    def _load(self, path, device):
        """-> (the model, 'gpu' or 'cpu')."""
        threads = max(1, (os.cpu_count() or 2) // 2)     # more than the physical cores makes llama.cpp slower
        options = dict(model_path=path, n_ctx=1024, verbose=False, n_threads=threads, n_threads_batch=threads)
        if device != 'cpu':
            if self._cpp.llama_supports_gpu_offload():    # true for a CUDA or Metal build
                try:
                    return self._cpp.Llama(n_gpu_layers=-1, **options, **self._one_gpu(device)), 'gpu'
                except (ValueError, RuntimeError) as e:
                    warnings.warn(f'the heteronym model did not load on the GPU ({e}); using the CPU', stacklevel=2)
            elif device != 'auto' or _torch_has_gpu():
                warnings.warn('this llama-cpp-python is built for the CPU only, so the GPU is not used by the '
                              'heteronym model: see the README', stacklevel=2)
        return self._cpp.Llama(n_gpu_layers=0, offload_kqv=False, **options), 'cpu'

    def _one_gpu(self, device):
        """The options that put the whole model on the CUDA device `device` names."""
        if not device.startswith('cuda'):
            return {}
        index = device.partition(':')[2]
        if not index:
            import torch
            index = torch.cuda.current_device()
        return {'main_gpu': int(index), 'split_mode': self._cpp.LLAMA_SPLIT_MODE_NONE}

    def _ask(self, question):
        """-> the probabilities of the answers A and B."""
        prompt = f'<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.llm.reset()
        self.llm.eval(self.llm.tokenize(prompt.encode(), add_bos=False, special=True))
        logits = self._cpp.llama_get_logits_ith(self.llm.ctx, -1)
        a, b = logits[self.a], logits[self.b]
        top = max(a, b)
        a, b = math.exp(a - top), math.exp(b - top)
        return a / (a + b), b / (a + b)

    def choose(self, lang, sentence, word, descriptions):
        """The index of the description that fits the [bracketed] word of `sentence`."""
        key = (lang, sentence, tuple(descriptions))
        with self._lock:
            if key not in self._cache:
                best = 0
                for other in range(1, len(descriptions)):
                    score = [0.0, 0.0]
                    for order in ((best, other), (other, best)):
                        question = (f'{LM_LANGS[lang]} sentence: {sentence}\nThe word "{word}" is marked with '
                                    f'[brackets]. Which is it here?\nA) {descriptions[order[0]]}\n'
                                    f'B) {descriptions[order[1]]}\nAnswer with the letter only.')
                        for k, p in zip(order, self._ask(question)):
                            score[k == other] += p
                    if score[1] > score[0]:
                        best = other
                if len(self._cache) >= 10_000:
                    self._cache.clear()
                self._cache[key] = best
            return self._cache[key]


class Heteronyms:
    """The table of heteronyms and the cue rules: lang -> word -> {sense: ipa}."""

    def __init__(self, path=TABLE_PATH):
        self.table = {}
        self._ids = {}
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    lang, word, sense, ipa = line.rstrip('\r\n').split('\t')
                    self.table.setdefault(lang, {}).setdefault(word, {})[sense] = ipa

    def __len__(self):
        return sum(len(v) for t in self.table.values() for v in t.values())

    def langs(self):
        return sorted(self.table)

    def readings(self, lang, norm):
        """The readings of a known heteronym, the default first (word^1, word^2, ... number them), else []."""
        senses = self.table.get(lang, {}).get(norm)
        if not senses:
            return []
        first = senses.get('default') or senses.get('noun')
        return list(dict.fromkeys(([first] if first else []) + list(senses.values())))

    def described(self, lang, norm):
        """[(ipa, what that reading means)] of a known heteronym, in the order of readings()."""
        senses = self.table.get(lang, {}).get(norm, {})
        out = []
        for ipa in self.readings(lang, norm):
            texts = [WORD_SENSES.get(norm, {}).get(k) or SENSES.get(k) for k, v in senses.items() if v == ipa]
            out.append((ipa, ', or '.join(dict.fromkeys(t for t in texts if t))))
        return out

    def ids(self, model, lang, norm, ipa):
        """The model's output ids for `ipa`: the word's own lexicon variant, else encoded like a pin."""
        key = (id(model), lang, norm, ipa)
        if key not in self._ids:
            found = None
            for v in (model.lexicon.get(norm, lang) if model.lexicon else None) or ():
                if model.vocab.to_ipa(v) == ipa:
                    found = v
                    break
            if found is None:
                from .pins import PinError
                try:
                    found = model.pins.encode(lang, ipa)
                except PinError:
                    found = None
            self._ids[key] = found
        return self._ids[key]

    def apply(self, model, lang, words, readings, chooser=None):
        """Words and their readings (ipa, source, ph, stress, length, tone) -> (the readings, heteronyms chosen;
        the indices of the words `chooser` (a LanguageModel) decided). Without one, or for a word on its own, a
        heteronym gets its default reading. A reading other than the dictionary's first has source 'context' when
        the model chose it."""
        out, asked = list(readings), set()
        table = self.table.get(lang)
        if not table:
            return out, asked
        for i, w in enumerate(words):
            r = readings[i]
            if r[1] != 'lexicon' or (len(w) > 1 and w.isupper()):
                continue
            norm = TN.normalize_word(w, lang)
            if norm not in table:
                continue
            described = self.described(lang, norm)
            ipa, source = described[0][0], 'lexicon'
            if chooser and lang in LM_LANGS and len(described) > 1 and len(words) > 1:
                start = max(0, i - WINDOW)
                sentence = list(words[start:i + WINDOW + 1])
                sentence[i - start] = f'[{w}]'
                ipa = described[chooser.choose(lang, ' '.join(x for x in sentence if x), w,
                                               [d for _, d in described])][0]
                source = 'context'
                asked.add(i)
            if ipa == r[0]:
                continue
            ids = self.ids(model, lang, norm, ipa)
            if ids is None:
                continue
            ph, st, ln, tn = model.vocab.decode_target(ids)
            out[i] = (model.vocab.to_ipa(ids), source, tuple(ph), tuple(st), tuple(ln), tuple(tn))
        return out, asked


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python -m zerzabar.heteronyms MODEL.pt')
    from .group_model import GroupModel
    m = GroupModel.load(sys.argv[1])
    h = Heteronyms()
    bad = n = 0
    for lang in h.langs():
        if lang not in m.vocab.langs:
            continue
        for word, senses in sorted(h.table[lang].items()):
            variants = [m.vocab.to_ipa(v) for v in (m.lexicon.get(word, lang) or [])] if m.lexicon else []
            for sense, ipa in senses.items():
                n += 1
                note = ''
                if ipa not in variants:
                    note = 'not a lexicon variant (encoded like a pin)'
                    if h.ids(m, lang, word, ipa) is None:
                        note = 'CANNOT BE ENCODED'
                        bad += 1
                    print(f'{lang}\t{word}\t{sense}\t{ipa}\t# {note}')
    print(f'{n} rows, {bad} bad', file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
