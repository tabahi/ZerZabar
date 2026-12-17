"""Pronunciation lexicon stored in a model file: dictionary words are looked up,
only unknown words go to the network.

Per language, the lexicon holds the sorted, normalized words (one UTF-8 blob,
'\\n'-joined) and, for each word, its reference variants as output ids (the
model's own output vocabulary, no <bos>/<eos>), first variant first. Each
language is zlib-compressed; it is unpacked into a dict on first use.

The data comes from the group's dictionary splits (training/lexicon.py builds it),
never from eSpeak NG rows.
"""
import zlib

import numpy as np

LEX_FORMAT = 'zerzabar-lexicon/1'


def pack(entries):
    """{word: [[ids], ...]} -> compact dict (bytes and arrays) for torch.save."""
    words = sorted(entries)
    var_off, ids, flat = [0], [0], []
    for w in words:
        for v in entries[w]:
            flat.extend(v)
            ids.append(len(flat))
        var_off.append(len(ids) - 1)
    blob = '\n'.join(words).encode('utf-8')
    dtype = np.uint8 if max(flat, default=0) < 256 else np.uint16
    return {'n': len(words),
            'words': zlib.compress(blob, 9),
            'var_off': zlib.compress(np.asarray(var_off, np.uint32).tobytes(), 9),
            'id_off': zlib.compress(np.asarray(ids, np.uint32).tobytes(), 9),
            'ids': zlib.compress(np.asarray(flat, dtype).tobytes(), 9),
            'dtype': np.dtype(dtype).name}


class Lexicon:
    """lang -> word -> list of output-id variants. Built from a model file's 'lexicon'."""

    def __init__(self, d):
        if d.get('format') != LEX_FORMAT:
            raise ValueError(f'not a {LEX_FORMAT} lexicon')
        self.d = d
        self.meta = d.get('meta', {})
        self._cache = {}

    @property
    def langs(self):
        return sorted(self.d['langs'])

    def size(self, lang):
        p = self.d['langs'].get(lang)
        return p['n'] if p else 0

    def _table(self, lang):
        t = self._cache.get(lang)
        if t is None:
            p = self.d['langs'].get(lang)
            if p is None:
                t = {}
            else:
                words = zlib.decompress(p['words']).decode('utf-8').split('\n')
                var_off = np.frombuffer(zlib.decompress(p['var_off']), np.uint32)
                id_off = np.frombuffer(zlib.decompress(p['id_off']), np.uint32)
                ids = np.frombuffer(zlib.decompress(p['ids']), np.dtype(p['dtype']))
                t = {w: (var_off[i], var_off[i + 1]) for i, w in enumerate(words)}
                t['\0arrays'] = (id_off, ids)
            self._cache[lang] = t
        return t

    def words(self, lang):
        """The words of `lang` (normalized), as a frozenset."""
        return frozenset(w for w in self._table(lang) if w != '\0arrays')

    def get(self, word, lang):
        """Normalized word -> [[ids], ...] (first variant first), or None."""
        t = self._table(lang)
        r = t.get(word)
        if r is None or word == '\0arrays':
            return None
        id_off, ids = t['\0arrays']
        return [ids[id_off[j]:id_off[j + 1]].tolist() for j in range(r[0], r[1])]
