"""Training loss: label-smoothed cross-entropy on the decoder, plus CTC on the encoder.

    loss = (1 - ctc_weight) * CE + ctc_weight * CTC

Both are computed in float32 (the forward pass runs in bf16).
CTC targets are the output ids without <eos>; blank is id 0 (<pad>), never a target.
"""
import torch
import torch.nn.functional as F

from zerzabar.g2p_model import PAD


def cross_entropy(logits, tgt_out, label_smoothing=0.1):
    return F.cross_entropy(logits.float().flatten(0, 1), tgt_out.flatten(),
                           ignore_index=PAD, label_smoothing=label_smoothing)


def ctc(ctc_logits, ctc_len, tgt_out, eos):
    targets = tgt_out.masked_fill(tgt_out == eos, PAD)
    tgt_len = (targets != PAD).sum(1)
    log_probs = ctc_logits.float().log_softmax(-1).transpose(0, 1)     # (S*k, B, V)
    return F.ctc_loss(log_probs, targets, ctc_len, tgt_len, blank=PAD,
                      reduction='mean', zero_infinity=True)


def g2p_loss(out, batch, eos, ctc_weight=0.3, label_smoothing=0.1):
    """out = model(src, tgt_in) -> (total, cross-entropy, CTC)."""
    logits, ctc_logits, ctc_len = out
    ce = cross_entropy(logits, batch['tgt_out'], label_smoothing)
    if not ctc_weight:
        return ce, ce, torch.zeros_like(ce)
    c = ctc(ctc_logits, ctc_len, batch['tgt_out'], eos)
    return (1 - ctc_weight) * ce + ctc_weight * c, ce, c
