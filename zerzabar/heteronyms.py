"""Heteronyms: words spelled alike and read differently (record, live, object, read, lead).

The dictionary lists every reading of such a word, in no useful order. The table `mappings/heteronyms.tsv` (lang,
word, sense, ipa), built by scripts/build_heteronyms.py from eSpeak NG's English rules (GPL-3.0-or-later; see
NOTICE.md) and hand-written French, Urdu, Mandarin and Russian lists, says which words these are, and which reading is the usual one. That default is what a heteronym gets:
you pick another with word^2 in the text. English words that differ in a final s / z (use, house, close, excuse, abuse)
are read by the words next to them, always, without a model (voicing.py). So are the noun / verb pairs (record, subject,
estimate) when heteronyms_auto is off and those words settle it; else they get the default.

With heteronyms_auto=True a language model picks the reading from the sentence instead (LM_LANGS). The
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
from . import voicing

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mappings', 'heteronyms.tsv')
# the language model of heteronyms_auto: a pinned file, so that a change on the Hub cannot change readings
LM_REPO = 'Tabahi/Qwen3.5-4B-Q6_K-quantized'
LM_FILE = 'Qwen3.5-4B-Q6_K.gguf'
LM_REVISION = 'b6e7ca2edf3df3f3fcf0cf107479397748a2cf1a'
LM_LANGS = {'en': 'English', 'fr': 'French', 'ur': 'Urdu', 'zh': 'Chinese', 'zh-Hant': 'Chinese', 'ru': 'Russian'}   # the languages the model was tested on
LM_SKIP = {'fr': {'plus'}, 'ur': {'کیا', 'سر'}, 'zh': {'乐', '藏'}, 'zh-Hant': {'樂', '藏'},
           'ru': {'войны', 'воды', 'слова', 'земли', 'села', 'начала', 'часа'}}     # left at the default: the model misreads them
WINDOW = 30                                        # words kept on each side of the heteronym
INSTALL = ('pip install llama-cpp-python huggingface_hub '
           '--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu')

# what each sense of the table means, as the model is told
SENSES = {'noun': 'a noun or an adjective', 'verb': 'a verb', 'past': 'a past tense or past participle',
          'sg': 'singular, genitive case: "of the ...", "from the ...", "without the ...", "two ..."',
          'pl': 'plural, nominative or accusative case: several of them, as the subject or the object'}
_PRESENT = 'present tense or base form of "read" (sounds like "reed")'
WORD_SENSES = {'en': {
    'read': {'noun': _PRESENT, 'verb': _PRESENT, 'past': 'past tense or past participle of "read" (sounds like "red")'},
    'wound': {'noun': 'an injury, or to injure', 'verb': 'an injury, or to injure',
              'past': 'past tense of "wind" (to coil or turn)'},
    'dove': {'noun': 'the bird', 'verb': 'past tense of "dive"', 'past': 'past tense of "dive"'},
    'content': {'noun': 'what something contains (a noun)', 'past': 'satisfied, happy (an adjective)'},
    'lead': {'default': 'to guide, or being in front', 'metal': 'the metal'},
    'bass': {'default': 'low musical sound or instrument', 'fish': 'the fish'},
    'tear': {'default': 'to rip, or a rip', 'cry': 'a drop from a crying eye'},
    'tears': {'default': 'drops from crying eyes', 'rip': 'rips'},
    'minute': {'default': 'sixty seconds', 'tiny': 'extremely small'},
    'polish': {'default': 'to make shiny, or a shining substance', 'nation': 'from Poland'},
    'sow': {'default': 'to plant seeds', 'pig': 'a female pig'},
    'bow': {'default': "a knot, a ribbon or an archer's weapon", 'bend': 'to bend forward, or the front of a ship'},
    'houses': {'default': 'the plural of "house", or the verb'},
}, 'fr': {
    'est': {'default': '"is" (a form of the verb "être")', 'east': '"east", the direction or region'},
    'fils': {'default': 'son or sons', 'thread': 'threads or wires (plural of "fil")'},
    'couvent': {'noun': 'a convent (a noun)', 'verb': 'a form of the verb "couver": to sit on eggs, brood or smoulder'},
    'convient': {'default': 'a form of "convenir": to suit, to agree or to admit',
                 'invite': 'a form of "convier": they invite'},
    'plus': {'default': '"no longer" or "not any more" (after "ne"), or "more" / "most" before an adjective or "de"',
             'more': '"plus" as in addition, or "more" at the end of a phrase, meaning a greater amount'},
    'tous': {'default': '"all" or "every" before a noun or determiner',
             'pronoun': 'a pronoun meaning "all of them" or "everyone", standing without a noun'},
    'sens': {'default': 'a noun: meaning, sense or direction', 'feel': 'a form of the verb "sentir": to feel or smell'},
    'os': {'default': 'one bone (singular)', 'plural': 'several bones (plural)'},
    'as': {'default': 'a form of the verb "avoir": you have', 'ace': 'an ace (a noun)'},
    'vis': {'default': 'a form of the verb "vivre" or "voir": live, lived or saw', 'screw': 'a screw, the hardware'},
    'lis': {'default': 'a form of the verb "lire": to read', 'lily': 'a lily, the flower'},
    'jet': {'default': 'a throw, spurt or stream', 'plane': 'a jet aircraft'},
    'cacher': {'default': 'the verb "to hide"', 'kosher': '"kosher", following Jewish dietary law'},
    'pressent': {'noun': 'a form of the verb "pressentir": he or she senses or foresees',
                 'verb': 'a form of the verb "presser": they hurry, press or squeeze'},
}, 'ur': {
    'کیا': {'default': 'a verb: did, done, or part of "was done" / "is done"',
            'what': 'a question word: "what", or the opening of a yes/no question'},
    'ہوا': {'default': '"happened", "became" or "was" (a verb)', 'air': 'air or wind (a noun)'},
    'رہا': {'default': '"stayed", "remained", or the "-ing" of a continuing action', 'free': 'released, set free'},
    'دور': {'default': 'an era, a period, or a round of talks or a game', 'far': 'far, distant or away'},
    'ملک': {'default': 'a country', 'name': 'Malik, a name or title of a person'},
    'قسم': {'default': 'a kind or type', 'oath': 'an oath, to swear'},
    'چین': {'default': 'the country China', 'peace': 'peace of mind, rest or comfort'},
    'علم': {'default': 'knowledge', 'flag': 'a flag or banner'},
    'عالم': {'default': 'the world, a state or condition, or part of a name', 'scholar': 'a religious scholar'},
    'سر': {'default': 'the head, or "sir"', 'note': 'a musical note or tune'},
    'ملا': {'default': '"got", "received", "met" or "mixed" (a verb)', 'cleric': 'a mullah, a Muslim cleric'},
    'میل': {'default': '"mail" as in e-mail, or harmony, matching or mixing', 'mile': 'a mile, the distance'},
    'پیر': {'default': 'Monday, or a saint or spiritual guide', 'foot': 'a foot, the body part'},
    'پل': {'default': 'a bridge', 'moment': 'a moment'},
    'بل': {'default': 'a bill: an invoice, or a proposed law', 'twist': 'a twist, a fold or a wrinkle'},
    'سن': {'default': 'a year or an age', 'listen': 'a form of the verb "to hear" or "to listen"'},
    'ترک': {'default': 'Turkish, or a Turk', 'quit': 'giving up, quitting or abandoning'},
    'سکے': {'default': '"could" or "can" (a verb)', 'coins': 'coins, money'},
    'بن': {'default': 'a form of the verb "to become" or "to be made"',
           'son': '"son of" inside an Arabic name, or "without"'},
    'بنا': {'default': '"made", "became" or "was built" (a verb)', 'basis': 'the basis or reason, or "without"'},
    'حسن': {'default': 'Hassan, the name of a person', 'beauty': 'beauty'},
    'حسین': {'default': 'Hussain, the name of a person', 'beautiful': 'beautiful'},
    'شکر': {'default': 'thanks, gratitude', 'sugar': 'sugar'},
}, 'zh': {
    '长': {'default': 'long, length, or lasting a long time', 'elder': 'elder, eldest, a head or chief, or to grow'},
    '为': {'default': 'to be, to become, to act as, to do, or "by" in a passive',
          'for': 'for, for the sake of, because of, or to (someone)'},
    '得': {'default': 'a particle after a verb or adjective, before how or how much it is done',
          'get': 'to get, obtain or gain, also as part of a word'},
    '地': {'default': 'a particle after a describing word, before a verb, like "-ly"',
          'ground': 'ground, land, place or region (a noun)'},
    '行': {'default': 'to go, to do, an action, a trip, or all right',
          'trade': 'a line of business, a shop or bank, or a row'},
    '还': {'default': 'still, yet, also or even (an adverb)',
          'return': 'to return or give back, or to repay (a verb)'},
    '重': {'default': 'heavy, serious, important, or weight', 'again': 'again, anew, or a layer'},
    '都': {'default': 'all, both or even (an adverb)', 'capital': 'a capital or big city, or part of a place name'},
    '应': {'default': 'should, ought to', 'respond': 'to respond, answer or cope with, or to correspond to'},
    '只': {'default': 'only, just', 'measure': 'a counting word for animals or single things, or single'},
    '干': {'default': 'to do, to work, or the main part or cadre', 'dry': 'dry, dried, or to interfere or concern'},
    '难': {'default': 'difficult, hard', 'disaster': 'a disaster or calamity'},
    '处': {'default': 'a place, a point, or an office',
          'handle': 'to deal with, to punish, to get along, or to be in a situation'},
    '调': {'default': 'to transfer, to move or send, to investigate, or a tune or tone',
          'adjust': 'to adjust, mix, season, mediate or tease'},
    '朝': {'default': 'a dynasty, the royal court, towards, or Korea', 'morning': 'morning, or a day'},
    '藏': {'default': 'to hide, to store or to collect',
          'tibet': 'Tibet or Tibetan, or a store of treasure or scriptures'},
    '率': {'default': 'a rate or ratio', 'lead': 'to lead or command, or frank or hasty'},
    '数': {'default': 'a number, or several', 'count': 'to count, or to be counted as the most'},
    '假': {'default': 'false, fake, artificial or if', 'holiday': 'a holiday, vacation or leave'},
    '乐': {'default': 'happy, joy, to enjoy or to laugh', 'music': 'music'},
    '弹': {'default': 'a bullet, shell or bomb', 'play': 'to play an instrument, to flick, or elastic'},
}, 'ru': {
    'все': {'all': '"all" or "everyone": plural, more than one person or thing', 'everything': '"everything" (singular), or "still", "all the time"'},
    'дома': {'default': '"at home", or one house: "of the house", "two houses"', 'houses': 'houses: plural, as the subject or the object'},
    'стоит': {'cost': 'costs, is worth, or "it is worth doing", "one should"', 'stand': 'stands, is standing, or is located'},
    'стоят': {'stand': 'they stand, are standing, or are located', 'cost': 'they cost, or are worth'},
    'среду': {'wednesday': 'Wednesday, the day', 'environment': 'an environment, surroundings or medium'},
    'вести': {'lead': 'a verb: to lead, conduct, drive or keep', 'news': 'a noun: news, tidings'},
    'связи': {'default': 'in the phrase "в связи": in connection with, because of', 'links': 'a noun: links, relations, contacts or communications'},
    'потом': {'then': 'then, later, afterwards', 'sweat': 'sweat'},
    'часа': {'number': "after a number (one and a half, two, three, four): hours or o'clock", 'hour': '"of an hour", as in half an hour, or "about one hour"'},
    'дорогой': {'dear': 'an adjective: expensive, dear or valuable', 'road': 'a noun: a road or way'},
    'дороги': {'road': 'a noun: a road or roads', 'dear': 'an adjective: they are dear or expensive'},
    'белок': {'protein': 'protein, the nutrient', 'squirrel': 'a squirrel or squirrels, the animal'},
    'белка': {'protein': 'protein, the nutrient', 'squirrel': 'a squirrel or squirrels, the animal'},
    'белки': {'protein': 'protein, the nutrient', 'squirrel': 'a squirrel or squirrels, the animal'},
    'полка': {'regiment': 'a regiment, a military unit', 'shelf': 'a shelf'},
    'полки': {'shelf': 'shelves', 'regiment': 'regiments, military units'},
    'замок': {'castle': 'a castle or castles', 'lock': 'a lock or locks, on a door'},
    'замка': {'castle': 'a castle or castles', 'lock': 'a lock or locks, on a door'},
    'замки': {'castle': 'a castle or castles', 'lock': 'a lock or locks, on a door'},
    'мука': {'flour': 'flour, for baking', 'torment': 'torment, suffering'},
    'муки': {'flour': 'flour, for baking', 'torment': 'torment, suffering'},
    'муку': {'flour': 'flour, for baking', 'torment': 'torment, suffering'},
    'орган': {'body': 'an organ of the body, or an official body or agency', 'music': 'the musical instrument'},
    'атлас': {'maps': 'a book of maps', 'satin': 'satin, the fabric'},
    'хлопок': {'cotton': 'cotton', 'clap': 'a clap or a bang, a sound'},
    'духи': {'perfume': 'perfume', 'spirits': 'spirits, ghosts'},
    'село': {'village': 'a village', 'sat': 'a verb: sat down, set (the sun), or ran down (a battery)'},
    'сорок': {'forty': 'the number forty', 'magpies': 'magpies, the birds'},
    'плачу': {'pay': 'I pay', 'cry': 'I cry, I weep'},
    'кружки': {'mug': 'a mug or mugs', 'circle': 'circles, or clubs for a hobby'},
    'стрелки': {'arrow': 'arrows, or the hands of a clock', 'shooter': 'shooters, riflemen'},
    'трусы': {'pants': 'underpants, shorts', 'cowards': 'cowards'},
    'целую': {'whole': 'a whole, entire (an adjective)', 'kiss': 'I kiss (a verb)'},
    'мою': {'my': '"my"', 'wash': 'I wash (a verb)'},
}}
# Traditional characters: the same words
WORD_SENSES['zh-Hant'] = {**WORD_SENSES['zh'], **{t: WORD_SENSES['zh'][s] for s, t in zip('长为还应难处调数乐弹', '長為還應難處調數樂彈')}}
NO_SPACES = {'zh', 'zh-Hant'}                       # the model is shown the sentence as it is written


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
    """The table of heteronyms: lang -> word -> {sense: ipa}."""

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
            texts = [WORD_SENSES.get(lang, {}).get(norm, {}).get(k) or SENSES.get(k) for k, v in senses.items() if v == ipa]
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
        the indices of the words that the sentence decided: the rules of voicing.py, or `chooser` (a
        LanguageModel)). Without either, or for a word on its own, a heteronym gets its default reading. A reading
        other than the dictionary's first has source 'context' when the sentence decided it."""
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
            if lang == 'en' and norm in voicing.WORDS and any(words[:i] + words[i + 1:]):
                ipa, source = table[norm][voicing.sense(words, i)], 'context'      # better than the model at these
                asked.add(i)
            elif chooser and lang in LM_LANGS and norm not in LM_SKIP.get(lang, ()) and len(described) > 1 and len(words) > 1:
                start = max(0, i - WINDOW)
                sentence = list(words[start:i + WINDOW + 1])
                sentence[i - start] = f'[{w}]'
                ipa = described[chooser.choose(lang, ('' if lang in NO_SPACES else ' ').join(x for x in sentence if x), w,
                                               [d for _, d in described])][0]
                source = 'context'
                asked.add(i)
            elif lang == 'en' and {'noun', 'verb'} <= table[norm].keys() and 'past' not in table[norm] and norm not in voicing.BY_EAR:
                found = voicing.noun_or_verb(words, i) if any(words[:i] + words[i + 1:]) else None
                if found:
                    ipa, source = table[norm][found], 'context'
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
