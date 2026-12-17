"""Lightning module: training step, evaluation with both decoders, optimizer.

Evaluation (valid every trainer.val_every steps, test at the end) decodes every
word with the autoregressive decoder (ar_, greedy) and with the CTC head (ctc_),
and in the final passes (final_eval = True, set by train.py) also with beam
search (beam_, cfg.eval.beam). It logs training/metrics.py rates: macro over
languages as val/ar_wa_all etc., per language as val_lang/<lang>/ar_wa_all etc.

With cfg.ema (e.g. 0.999) an exponential moving average of the weights is kept
(ema_model) and used for every evaluation and for the exported model file.
"""
import copy
import math

import lightning as L
import torch

from zerzabar.g2p_model import G2PModel
from training.losses import g2p_loss
from training.metrics import Tally, score

DECODERS = ('ar', 'ctc')
FINAL_DECODERS = ('ar', 'beam', 'ctc')


class G2PLit(L.LightningModule):
    def __init__(self, cfg, vocab):
        super().__init__()
        self.cfg = cfg
        self.vocab = vocab
        self.model = G2PModel(vocab.n_in, vocab.n_out, **cfg.model)
        self.save_hyperparameters({'cfg': dict(cfg), 'vocab_hash': vocab.d['hash'],
                                   'n_params': self.model.n_params()})
        self.evalsets = None             # set by train.py: {'valid': EvalSet, 'test': EvalSet}
        self.last_eval = {}              # split -> {decoder: Tally}
        self.final_eval = False          # True: add beam search (train.py, after training)
        self.ema_decay = cfg.get('ema') or 0.0
        if self.ema_decay:
            self.ema_model = copy.deepcopy(self.model).requires_grad_(False)

    @property
    def eval_model(self):
        """The weights evaluated and exported: the EMA copy if there is one."""
        return self.ema_model if self.ema_decay else self.model

    def on_train_batch_end(self, *_):
        if not self.ema_decay:
            return
        step = self.global_step
        d = min(self.ema_decay, (1 + step) / (10 + step))      # short memory early on
        with torch.no_grad():
            for e, p in zip(self.ema_model.parameters(), self.model.parameters()):
                e.lerp_(p.detach(), 1 - d)

    # ------------------------------------------------------------ training

    def training_step(self, batch, _):
        out = self.model(batch['src'], batch['tgt_in'])
        loss, ce, ctc = g2p_loss(out, batch, self.vocab.eos, self.cfg.loss.ctc_weight,
                                 self.cfg.loss.label_smoothing)
        B = batch['src'].size(0)
        self.log_dict({'train/loss': loss, 'train/ce': ce, 'train/ctc': ctc,
                       'train/rows': float(B)}, batch_size=B, prog_bar=False)
        self.log('loss', loss, prog_bar=True, logger=False, batch_size=B)
        return loss

    # ------------------------------------------------------------ evaluation

    def _start(self, split):
        self._tally = {d: Tally() for d in (FINAL_DECODERS if self.final_eval else DECODERS)}
        self.eval_model.eval()
        self._split = split

    def _eval_step(self, batch):
        es = self.evalsets[self._split]
        m, v = self.eval_model, self.vocab
        preds = {'ar': m.greedy_decode(batch['src'], v.bos, v.eos), 'ctc': m.ctc_decode(batch['src'])}
        if 'beam' in self._tally:
            e = self.cfg.get('eval') or {}
            preds['beam'] = m.beam_decode(batch['src'], v.bos, v.eos, beam=e.get('beam', 5),
                                          length_penalty=e.get('length_penalty', 1.0))
        for d, seqs in preds.items():
            for wid, li, seq in zip(batch['wid'].tolist(), batch['lang'].tolist(), seqs):
                self._tally[d].add(self.vocab.data_langs[li], score(self.vocab, seq, es.refs[wid]))

    def _end(self, prefix):
        for d, t in self._tally.items():
            mac = t.macro()
            for k, v in mac.items():
                if v == v:
                    self.log(f'{prefix}/{d}_{k}', v, prog_bar=(d == 'ar' and k == 'wa_all'))
            key = self.cfg.get('key_langs')
            if key:
                for k, v in t.macro(key).items():
                    if v == v:
                        self.log(f'{prefix}/{d}_key_{k}', v)
            unseen = self.vocab.heldout               # fallback model: languages never trained on
            if unseen:
                for k, v in t.macro(unseen).items():
                    if v == v:
                        self.log(f'{prefix}/{d}_unseen_{k}', v)
            for lang, r in t.per_lang().items():
                for k in ('wa_ph', 'wa_all', 'per'):
                    self.log(f'{prefix}_lang/{lang}/{d}_{k}', r[k])
        self.last_eval[self._split] = self._tally
        if self.trainer.is_global_zero:
            key = self.cfg.get('key_langs')
            print(f'\n[{prefix} step {self.global_step}] ' + '  '.join(
                f'{d}: wa_all {t.macro()["wa_all"]:.1f} wa_ph {t.macro()["wa_ph"]:.1f} '
                f'per {t.macro()["per"]:.2f} wa_rep {t.macro()["wa_rep"]:.1f}'
                + (f' key {t.macro(key)["wa_all"]:.1f}' if key else '')
                + (f' unseen wa_ph {t.macro(self.vocab.heldout)["wa_ph"]:.1f} '
                   f'per {t.macro(self.vocab.heldout)["per"]:.2f}' if self.vocab.heldout else '')
                for d, t in self._tally.items()), flush=True)

    def on_validation_epoch_start(self):
        self._start('valid')

    def validation_step(self, batch, _):
        self._eval_step(batch)

    def on_validation_epoch_end(self):
        self._end('val')

    def on_test_epoch_start(self):
        self._start('test')

    def test_step(self, batch, _):
        self._eval_step(batch)

    def on_test_epoch_end(self):
        self._end('test')

    # ------------------------------------------------------------ optimizer

    def configure_optimizers(self):
        o = self.cfg.optim
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            (decay if p.dim() >= 2 and 'emb' not in n else no_decay).append(p)
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': o.weight_decay},
                                 {'params': no_decay, 'weight_decay': 0.0}],
                                lr=o.lr, betas=tuple(o.betas))
        total, warm, floor = self.cfg.trainer.max_steps, o.warmup_steps, o.min_lr_ratio

        def lr_at(step):
            if step < warm:
                return (step + 1) / warm
            t = min(1.0, (step - warm) / max(1, total - warm))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sched, 'interval': 'step'}}
