"""Lightning data module: training batches and the valid/test word sets of one language group.

Training is an endless stream (training/data/dataset.py TrainBatches): steps,
not epochs, count. Evaluation batches carry 'wid' (word ids), so each
prediction is scored against all variants of its word (EvalSet.refs).
"""
import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from training.data.dataset import EvalSet, TrainBatches
from training.data.vocab import load as load_vocab


class _Stream(IterableDataset):
    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return self.batches


class _Fixed(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def eval_items(evalset, batch_size):
    items = []
    for batch, wids in evalset.batches(batch_size=batch_size):
        batch = {'src': batch['src'], 'lang': batch['lang'], 'wid': torch.tensor(wids)}
        items.append(batch)
    return items


class G2PData(L.LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.vocab = load_vocab(cfg.lang_group)
        self.evalsets = {}

    def setup(self, stage=None):
        d = self.cfg.data
        bad = [l for l in (d.get('langs') or []) if l not in self.vocab.langs]
        if bad:
            raise ValueError(f'data.langs {bad}: not in {self.cfg.lang_group} ({self.vocab.langs})')
        if stage in (None, 'fit') and not hasattr(self, 'train'):
            self.train = TrainBatches(self.vocab, alpha=d.alpha, espeak_max=d.espeak_max,
                                      espeak_weight=d.espeak_weight,
                                      max_share_factor=d.max_share_factor,
                                      max_tokens=d.max_tokens, max_src=d.max_src,
                                      max_tgt=d.max_tgt, seed=self.cfg.seed,
                                      langs=d.get('langs'),
                                      tag_dropout=d.get('tag_dropout') or 0.0,
                                      own_repeat=d.get('own_repeat') or 1,
                                      lang_share=d.get('lang_share'),
                                      shipped_share=d.get('shipped_share'))
        for split in ('valid', 'test'):
            if split not in self.evalsets:
                self.evalsets[split] = EvalSet(self.vocab, split, langs=d.get('langs'))

    def train_dataloader(self):
        return DataLoader(_Stream(self.train), batch_size=None, num_workers=0)

    def _eval_loader(self, split):
        return DataLoader(_Fixed(eval_items(self.evalsets[split], self.cfg.data.eval_batch_size)),
                          batch_size=None, num_workers=0)

    def val_dataloader(self):
        return self._eval_loader('valid')

    def test_dataloader(self):
        return self._eval_loader('test')
