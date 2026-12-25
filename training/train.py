"""Train one G2P model from a config file.

    python -m training.train training/cfg/v001_abjad_a.yml
    python -m training.train training/cfg/v001_abjad_a.yml --resume    # continue from <checkpoint_dir>/<name>-last.ckpt
    python -m training.train training/cfg/v001_abjad_a.yml --smoke     # 200 steps, no wandb, <name>_smoke

Needs the group's data: tmp/preprocessed/<lang_group>/ with vocab.json
(training/docs/<lang_group>.md, "Rebuild").

Weights, in cfg.checkpoint_dir (default tmp/checkpoints/<lang_group>/):

    <name>-best-step=N.ckpt  Lightning checkpoint, best by cfg.monitor
    <name>-last.ckpt         Lightning checkpoint, latest (for --resume)
    <name>.pt                the best checkpoint as a model file for model/inference.py

Start from other weights with cfg.init_from (a .ckpt or model .pt). Reports, in tmp/runs/<name>/:

    report_valid.md  per-language metrics of both decoders, best checkpoint,
    report_test.md   with the CharsiuG2P baseline beside them
    config.yml       the config the run used
    wandb/           wandb's local files
"""
import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import lightning as L                                              # noqa: E402
import torch                                                       # noqa: E402
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint   # noqa: E402
from lightning.pytorch.loggers import WandbLogger                  # noqa: E402

from zerzabar.group_model import FORMATS, save_bundle                            # noqa: E402
from training import config as C                                   # noqa: E402
from training.data.describe import read_baseline                   # noqa: E402
from training.datamodule import G2PData                            # noqa: E402
from training.lexicon import attach                                # noqa: E402
from training.lit_module import G2PLit                             # noqa: E402


def write_report(path, cfg, tallies, split, step, n_params):
    base = read_baseline(cfg.lang_group, split) if split == 'test' else read_baseline(cfg.lang_group, 'valid')
    ar, ctc, beam = tallies['ar'], tallies['ctc'], tallies.get('beam')
    L_ = [f'# {cfg.name}: {split}', '',
          f'Best checkpoint (step {step}, {n_params / 1e6:.1f}M parameters'
          + (', EMA weights' if cfg.get('ema') else '') + '). `ar` = autoregressive decoder, greedy (main); '
          f'`beam` = the same with beam search (beam {(cfg.get("eval") or {}).get("beam", 5)}); `ctc` = CTC head. '
          'Metrics: `training/metrics.py`; `wa_rep` = full-label accuracy on words with the same phone twice in a '
          'row. CharsiuG2P = baseline word accuracy on tokens (wa_ph).', '',
          '| lang | words | ar wa_ph | ar wa_ph_st | ar wa_all | ar PER | ar wa_rep (n) | beam wa_all | beam PER '
          '| ctc wa_ph | ctc wa_all | ctc wa_rep | CharsiuG2P wa_ph |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']

    def f(x, p=1):
        return '–' if x != x else f'{x:.{p}f}'

    nan = {'wa_all': float('nan'), 'per': float('nan')}
    pa, pc = ar.per_lang(), ctc.per_lang()
    pb = beam.per_lang() if beam else {}
    for lang in pa:
        a, c, bm = pa[lang], pc[lang], pb.get(lang, nan)
        b = base.get(lang, ('–',))[0]
        L_.append(f'| {lang} | {a["n"]:,} | {f(a["wa_ph"])} | {f(a["wa_ph_st"])} | {f(a["wa_all"])} | '
                  f'{f(a["per"], 2)} | {f(a["wa_rep"])} ({a["rep_n"]}) | {f(bm["wa_all"])} | {f(bm["per"], 2)} | '
                  f'{f(c["wa_ph"])} | {f(c["wa_all"])} | {f(c["wa_rep"])} | {b} |')
    key = cfg.get('key_langs')
    rows = [('**macro**', ar.macro(), ctc.macro(), beam.macro() if beam else nan),
            ('**micro**', ar.micro(), ctc.micro(), beam.micro() if beam else nan)]
    if key:
        rows.insert(0, (f'**key ({", ".join(key)})**', ar.macro(key), ctc.macro(key),
                        beam.macro(key) if beam else nan))
    for name, a, c, bm in rows:
        L_.append(f'| {name} | | {f(a["wa_ph"])} | {f(a["wa_ph_st"])} | {f(a["wa_all"])} | {f(a["per"], 2)} | '
                  f'{f(a["wa_rep"])} | {f(bm["wa_all"])} | {f(bm["per"], 2)} | {f(c["wa_ph"])} | '
                  f'{f(c["wa_all"])} | {f(c["wa_rep"])} | |')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L_) + '\n')
    print('wrote', path)


OUTPUT_ROWS = ('tgt_emb.weight', 'out.weight', 'out.bias', 'ctc_out.weight', 'ctc_out.bias')     # one row per output id


def add_output_rows(sd, old, new, like):
    """The state dict of a model whose output vocabulary `old` was extended at the end (`new`): its rows stay, and each
    added token starts as a copy of the token `like` names for it (cfg.init_new_tokens: {ɽ: r})."""
    if new[:len(old)] != old:
        raise SystemExit('init_new_tokens: the output vocabulary is not the old one with tokens added at the end')
    rows = list(range(len(old))) + [old.index(like[t]) for t in new[len(old):]]
    return {k: v[rows] if k in OUTPUT_ROWS else v for k, v in sd.items()}


def init_weights(model, path, vocab, like=None):
    """Copy weights from a Lightning .ckpt or a model .pt into `model`, tensor by
    tensor where names and shapes match; everything else keeps its new init."""
    b = torch.load(path, map_location='cpu', weights_only=False)
    if b.get('format') in FORMATS:
        sd, other_hash = b['state_dict'], b['vocab'].get('hash')   # float16 in model files: own.update casts
        if like and b['vocab']['output'] != vocab.out_tokens:
            if b['vocab']['input'] != vocab.in_tokens:
                raise SystemExit(f'{path}: another input vocabulary')
            sd, other_hash = add_output_rows(sd, b['vocab']['output'], vocab.out_tokens, like), None
    else:
        pre = 'ema_model.' if any(k.startswith('ema_model.') for k in b['state_dict']) else 'model.'
        sd = {k[len(pre):]: v for k, v in b['state_dict'].items() if k.startswith(pre)}
        other_hash = b.get('hyper_parameters', {}).get('vocab_hash')
    own = model.state_dict()
    take = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(k for k in own if k not in take)
    own.update({k: v.to(own[k].dtype) for k, v in take.items()})
    model.load_state_dict(own)
    print(f'init_from {path}: {len(take)}/{len(own)} tensors loaded'
          + (f'; kept new: {", ".join(skipped)}' if skipped else ''))
    if other_hash and other_hash != vocab.d['hash']:
        print(f'  note: its vocabulary differs ({other_hash} vs {vocab.d["hash"]}): ids of the same '
              'size may mean different characters or tokens')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cfg')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='200 steps, validate at 100, no wandb')
    a = ap.parse_args()
    cfg = C.load(a.cfg)
    if a.smoke:
        cfg['name'] += '_smoke'
        cfg['run_dir'] += '_smoke'
        cfg['checkpoint_dir'] = os.path.join(cfg['run_dir'], 'checkpoints')
        cfg['trainer'] = dict(cfg['trainer'], max_steps=200, val_every=100)
        cfg['optim'] = dict(cfg['optim'], warmup_steps=50)
        cfg['wandb'] = dict(cfg['wandb'], mode='disabled')
    run_dir = cfg.run_dir
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(a.cfg, os.path.join(run_dir, 'config.yml'))

    L.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision('high')
    dm = G2PData(cfg)
    dm.setup('fit')
    lit = G2PLit(cfg, dm.vocab)
    lit.evalsets = dm.evalsets
    if cfg.init_from and not a.resume:
        init_weights(lit.model, cfg.init_from, dm.vocab, cfg.get('init_new_tokens'))
        if lit.ema_decay:
            lit.ema_model.load_state_dict(lit.model.state_dict())
    n_params = lit.model.n_params()
    print(f'{cfg.name}: {n_params / 1e6:.2f}M parameters ({4 * n_params / 2**20:.0f} MB float32)')

    w = cfg.wandb
    logger = WandbLogger(project=w.project, entity=w.get('entity'), name=cfg.name, save_dir=run_dir,
                         mode=w.get('mode', 'online'), tags=list(w.get('tags') or []),
                         config={**dict(cfg), 'n_params': n_params}, id=cfg.name if a.resume else None,
                         resume='allow' if a.resume else None)
    ck_dir = cfg.checkpoint_dir
    ckpt = ModelCheckpoint(dirpath=ck_dir, filename=cfg.name + '-best-{step}',
                           monitor=cfg.monitor, mode='max', save_top_k=1, save_last=True)
    ckpt.CHECKPOINT_NAME_LAST = cfg.name + '-last'
    t = cfg.trainer
    trainer = L.Trainer(accelerator='gpu', devices=list(t.devices), precision=t.precision,
                        max_steps=t.max_steps, val_check_interval=t.val_every,
                        check_val_every_n_epoch=None, log_every_n_steps=t.log_every,
                        gradient_clip_val=t.grad_clip, default_root_dir=run_dir, logger=logger,
                        callbacks=[ckpt, LearningRateMonitor('step')], num_sanity_val_steps=0)
    last = os.path.join(ck_dir, cfg.name + '-last.ckpt')
    trainer.fit(lit, dm, ckpt_path=last if a.resume and os.path.exists(last) else None)

    best = ckpt.best_model_path or last
    state = torch.load(best, map_location='cpu', weights_only=False)
    lit.load_state_dict(state['state_dict'])
    step = state.get('global_step')
    model_file = os.path.join(ck_dir, cfg.name + '.pt')
    save_bundle(model_file, lit.eval_model, dm.vocab,
                extra={'name': cfg.name, 'step': step, 'checkpoint': os.path.basename(best),
                       'monitor': cfg.monitor, 'score': float(ckpt.best_model_score or 'nan'),
                       # the languages it was trained on when not the whole group: zerzabar.G2P
                       # uses such a model (a fine-tune) for those languages only
                       'langs': list(cfg.data.get('langs') or []) or None})
    print('wrote', model_file, 'from', best)
    if cfg.get('lexicon', True):
        attach(model_file)
    lit.final_eval = True
    trainer.validate(lit, dm)
    write_report(os.path.join(run_dir, 'report_valid.md'), cfg, lit.last_eval['valid'], 'valid', step, n_params)
    trainer.test(lit, dm)
    write_report(os.path.join(run_dir, 'report_test.md'), cfg, lit.last_eval['test'], 'test', step, n_params)


if __name__ == '__main__':
    main()
