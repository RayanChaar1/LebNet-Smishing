"""A small transformer encoder, trained from scratch on the SMS corpus.

Why bother, when naive Bayes already scores 0.92 macro F1
---------------------------------------------------------
Not to win. The project claims the Lebanese failure is caused by the training
data containing no Arabic, and the strongest objection to that claim is that only
shallow models were tried. eval/run_model_families.py already shows a neural
network doing *worse* out of distribution than naive Bayes; this closes the
argument with the architecture that actually defines modern NLP.

It is deliberately character-level. A word-level model has literally no entry for
any Arabic word, which makes the outcome trivially predetermined. Characters give
the model the fairest possible shot: Arabic script and Arabizi at least decompose
into symbols, and Arabizi is mostly Latin characters the model has seen. If the
transfer gap survives even that, the gap is about knowledge the data never had.

What this is not
----------------
This is a ~200k-parameter encoder trained on 4,776 messages. It is not a
pretrained language model. The distinction matters for the conclusion: what a
modern multilingual LLM brings to this problem is not architecture, it is
pretraining on Arabic that this corpus cannot provide. Testing that properly
needs a pretrained multilingual model, which is named as future work rather than
guessed at.

Implements the pieces from the transformers and LLM lectures directly rather than
importing them: learned token and positional embeddings, multi-head self-attention
with a padding mask, residual connections with layer norm, and mean pooling into
a classifier head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LEN = 160
SEED = 42


@dataclass
class Vocab:
    """Character vocabulary built from the training split only.

    Building it from all data would leak the test distribution, and building it
    from the Lebanese probes would hand the model Arabic characters that its
    training data never contained - which is the very thing under test.
    """

    stoi: dict[str, int]

    PAD, UNK = 0, 1

    @classmethod
    def build(cls, texts: list[str], min_count: int = 3) -> "Vocab":
        counts: dict[str, int] = {}
        for t in texts:
            for ch in t.lower():
                counts[ch] = counts.get(ch, 0) + 1
        chars = sorted(c for c, n in counts.items() if n >= min_count)
        stoi = {c: i + 2 for i, c in enumerate(chars)}  # 0 = PAD, 1 = UNK
        return cls(stoi)

    def __len__(self) -> int:
        return len(self.stoi) + 2

    def encode(self, text: str) -> list[int]:
        ids = [self.stoi.get(ch, self.UNK) for ch in text.lower()[:MAX_LEN]]
        return ids + [self.PAD] * (MAX_LEN - len(ids))

    def unk_rate(self, text: str) -> float:
        """Share of characters the training data never contained.

        This is the diagnostic that explains the model's behaviour on Arabic
        better than any accuracy number.
        """
        chars = text.lower()[:MAX_LEN]
        if not chars:
            return 0.0
        return sum(ch not in self.stoi for ch in chars) / len(chars)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positions, as in the original formulation."""

    def __init__(self, d_model: int, max_len: int = MAX_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class SelfAttentionBlock(nn.Module):
    """Multi-head self-attention + feed-forward, both residual and pre-normed."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # key_padding_mask marks positions to ignore, so padding cannot
        # contribute to any token's representation.
        attn, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + attn
        return x + self.ff(self.norm2(x))


class SmishingTransformer(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=Vocab.PAD)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad_mask = ids == Vocab.PAD
        x = self.drop(self.pos(self.embed(ids)))
        for block in self.blocks:
            x = block(x, pad_mask)
        x = self.norm(x)
        # Mean-pool over real tokens only.
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return self.head(pooled)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train(model: nn.Module, Xtr: torch.Tensor, ytr: torch.Tensor,
          Xva: torch.Tensor, yva: torch.Tensor, class_weight: torch.Tensor,
          epochs: int = 30, batch_size: int = 64, lr: float = 3e-3,
          verbose: bool = True) -> nn.Module:
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * max(1, len(Xtr) // batch_size + 1)
    )
    best_state, best_va = None, -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx], weight=class_weight)
            loss.backward()
            # Clipping matters here: a small model on short noisy text produces
            # occasional very large gradients early in training.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss) * len(idx)

        model.eval()
        with torch.no_grad():
            va_pred = model(Xva).argmax(1)
            va_acc = float((va_pred == yva).float().mean())
        if va_acc > best_va:
            best_va = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"    epoch {epoch:>3}  loss {total / len(Xtr):.4f}  val acc {va_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def encode_batch(vocab: Vocab, texts: list[str]) -> torch.Tensor:
    return torch.tensor(np.array([vocab.encode(t) for t in texts]), dtype=torch.long)
