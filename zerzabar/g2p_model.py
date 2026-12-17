"""The G2P network: a character Transformer encoder-decoder with a CTC head.

    encoder   input ids -> embedding * sqrt(d) + sinusoidal positions
              -> pre-norm Transformer encoder
    decoder   output ids (teacher forcing: <bos> + target) -> pre-norm causal
              Transformer decoder with cross-attention -> logits over output ids
              (the main path; greedy_decode)
    CTC head  each encoder position -> ctc_upsample positions (one linear
              layer, then a reshape) -> logits over output ids, blank = id 0
              (<pad>, never a target). Trained as an extra loss; ctc_decode
              gives a second, non-autoregressive decoder from the same model.

The upsampling is needed because CTC emits at most one token per position and
the output is often longer than the word (abjad: 1.6 tokens per letter). CTC
merges equal neighbours unless a blank separates them, so a doubled phone (r r)
costs one position more; with 3 positions per input id that is almost always
available. The autoregressive decoder emits one token per step and never
merges.

Everything is plain torch.nn (no custom ops), so encoder and decoder export to
ONNX as two graphs; the greedy loop runs outside.
"""
import math

import torch
from torch import nn

PAD = 0


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x):
        return x + self.pe[:x.size(1)].to(x.dtype)


class G2PModel(nn.Module):
    """Sizes come from the `model:` section of a training config, the vocabulary
    sizes from vocab.json (n_in, n_out)."""

    def __init__(self, n_in, n_out, d_model=256, n_heads=4, enc_layers=4, dec_layers=3,
                 ff=1024, dropout=0.1, ctc_upsample=3, tie_embeddings=True, max_len=256):
        super().__init__()
        self.cfg = dict(n_in=n_in, n_out=n_out, d_model=d_model, n_heads=n_heads,
                        enc_layers=enc_layers, dec_layers=dec_layers, ff=ff, dropout=dropout,
                        ctc_upsample=ctc_upsample, tie_embeddings=tie_embeddings, max_len=max_len)
        self.d_model = d_model
        self.ctc_upsample = ctc_upsample
        self.src_emb = nn.Embedding(n_in, d_model, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_out, d_model, padding_idx=PAD)
        self.pos = SinusoidalPositions(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(d_model, n_heads, ff, dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, n_out)
        if tie_embeddings:
            self.out.weight = self.tgt_emb.weight
        self.ctc_up = nn.Linear(d_model, d_model * ctc_upsample)
        self.ctc_norm = nn.LayerNorm(d_model)
        self.ctc_out = nn.Linear(d_model, n_out)
        # Embeddings start at std 1/sqrt(d): scaled by sqrt(d) on input they have
        # unit size, like the positions. (PyTorch's default std 1 makes them 16x
        # too large at d=256, and a tied output layer then only echoes its input.)
        for emb in (self.src_emb, self.tgt_emb):
            nn.init.normal_(emb.weight, 0.0, d_model ** -0.5)
            with torch.no_grad():
                emb.weight[PAD].zero_()

    # ------------------------------------------------------------ pieces

    def encode(self, src):
        """src (B, S) -> memory (B, S, d), padding mask (B, S), True = pad."""
        mask = src == PAD
        x = self.drop(self.pos(self.src_emb(src) * math.sqrt(self.d_model)))
        return self.encoder(x, src_key_padding_mask=mask), mask

    def decode(self, tgt_in, memory, src_mask):
        """tgt_in (B, T), memory -> logits (B, T, n_out)."""
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        y = self.drop(self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d_model)))
        y = self.decoder(y, memory, tgt_mask=causal, tgt_key_padding_mask=tgt_in == PAD,
                         memory_key_padding_mask=src_mask)
        return self.out(y)

    def ctc_logits(self, memory, src_mask):
        """memory (B, S, d) -> CTC logits (B, S*k, n_out), frame lengths (B,)."""
        B, S, d = memory.shape
        k = self.ctc_upsample
        h = self.ctc_up(memory).view(B, S * k, d)
        logits = self.ctc_out(self.ctc_norm(torch.nn.functional.gelu(h)))
        lengths = (~src_mask).sum(1) * k
        return logits, lengths

    def forward(self, src, tgt_in):
        """Training pass -> (decoder logits (B, T, V), CTC logits (B, S*k, V), CTC lengths (B,))."""
        memory, mask = self.encode(src)
        logits = self.decode(tgt_in, memory, mask)
        ctc, ctc_len = self.ctc_logits(memory, mask)
        return logits, ctc, ctc_len

    # ------------------------------------------------------------ decoding

    @torch.no_grad()
    def greedy_decode(self, src, bos, eos, max_len=None):
        """Autoregressive greedy decoding -> list of id lists (no <bos>, cut at <eos>).

        The prefix is recomputed each step (no cache): outputs are short (< 100)."""
        memory, mask = self.encode(src)
        B = src.size(0)
        if max_len is None:
            max_len = min(self.cfg['max_len'] - 1, 2 * src.size(1) + 10)
        ys = torch.full((B, 1), bos, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, mask)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, PAD)
            ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
            done |= nxt == eos
            if done.all():
                break
        out = []
        for row in ys[:, 1:].tolist():
            seq = []
            for i in row:
                if i == eos or i == PAD:
                    break
                seq.append(i)
            out.append(seq)
        return out

    @torch.no_grad()
    def beam_decode(self, src, bos, eos, beam=5, length_penalty=1.0, max_len=None):
        """Autoregressive beam search -> list of id lists (no <bos>, cut at <eos>).

        Keeps the `beam` best prefixes per word; a finished prefix (ended by <eos>)
        keeps its score. The best is picked by log-probability / length^length_penalty
        (0 = raw log-probability, which favours short outputs)."""
        memory, mask = self.encode(src)
        B, K, dev = src.size(0), beam, src.device
        if max_len is None:
            max_len = min(self.cfg['max_len'] - 1, 2 * src.size(1) + 10)
        memory = memory.repeat_interleave(K, 0)
        mask = mask.repeat_interleave(K, 0)
        ys = torch.full((B * K, 1), bos, dtype=torch.long, device=dev)
        score = torch.full((B, K), float('-inf'), device=dev)
        score[:, 0] = 0.0                                   # one live prefix to start
        done = torch.zeros(B * K, dtype=torch.bool, device=dev)
        length = torch.zeros(B * K, device=dev)
        for _ in range(max_len):
            logp = self.decode(ys, memory, mask)[:, -1].float().log_softmax(-1)      # (B*K, V)
            V = logp.size(-1)
            # A finished prefix can only continue with <pad>, at no cost.
            fin = torch.full_like(logp, float('-inf'))
            fin[:, PAD] = 0.0
            logp = torch.where(done.unsqueeze(1), fin, logp)
            cand = (score.view(-1, 1) + logp).view(B, K * V)
            score, idx = cand.topk(K, dim=1)
            src_beam = (idx // V) + torch.arange(B, device=dev).unsqueeze(1) * K
            tok = (idx % V).view(-1)
            src_beam = src_beam.view(-1)
            ys = torch.cat([ys[src_beam], tok.unsqueeze(1)], 1)
            done = done[src_beam] | (tok == eos)
            length = length[src_beam] + (tok != PAD).float()
            if done.all():
                break
        norm = score.view(-1) / length.clamp(min=1) ** length_penalty if length_penalty else score.view(-1)
        best = norm.view(B, K).argmax(1) + torch.arange(B, device=dev) * K
        out = []
        for row in ys[best, 1:].tolist():
            seq = []
            for i in row:
                if i == eos or i == PAD:
                    break
                seq.append(i)
            out.append(seq)
        return out

    @torch.no_grad()
    def ctc_decode(self, src):
        """CTC greedy decoding -> list of id lists: best id per position, equal
        neighbours merged, blanks removed (a blank between two equal ids keeps both)."""
        memory, mask = self.encode(src)
        logits, lengths = self.ctc_logits(memory, mask)
        best = logits.argmax(-1).tolist()
        out = []
        for row, n in zip(best, lengths.tolist()):
            seq, prev = [], PAD
            for i in row[:n]:
                if i != prev and i != PAD:
                    seq.append(i)
                prev = i
            out.append(seq)
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
