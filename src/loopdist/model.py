"""루프 트랜스포머 인코더(Ouro, arXiv 2510.25741 방식). 같은 층 묶음을 loops 번 다시 쓴다(가중치 공유).

멈춤 게이트(exit_gate)가 있으면 반복마다 [CLS] 상태에서 멈출 확률 λ_t 를 내고, 논문 식 3 의 분포
p(t) = λ_t Π_{j<t}(1 - λ_j), 마지막 반복은 남은 확률 전부를 만든다.
"""

import torch
from torch import nn

from loopdist.data import PAD


class LoopedEncoder(nn.Module):
    def __init__(self, vocab, dim=64, layers=1, heads=4, loops=4, dropout=0.0, exit_gate=True):
        super().__init__()
        self.loops = loops
        self.mask_id = vocab + 1
        self.embed = nn.Embedding(vocab + 2, dim, padding_idx=PAD)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab + 2)
        self.gate = nn.Linear(dim, 1) if exit_gate else None

    def encode_steps(self, tokens, pad):
        """tokens (B, L), pad (B, L) -> 반복마다의 (B, L + 1, dim). 0 번 자리는 [CLS]."""
        x = torch.cat([self.cls.expand(len(tokens), -1, -1), self.embed(tokens)], dim=1)
        pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        h = self.encoder(x, src_key_padding_mask=pad)
        states = [self.norm(h)]
        for _ in range(self.loops - 1):
            h = self.encoder(h, src_key_padding_mask=pad)
            states.append(self.norm(h))
        return states

    def exit_distribution(self, states):
        if self.gate is None or len(states) == 1:
            p = torch.zeros(len(states[0]), len(states), device=states[0].device)
            p[:, -1] = 1.0
            return p
        lam = torch.cat([torch.sigmoid(self.gate(s[:, 0]).float()) for s in states[:-1]], dim=1)
        survive = torch.cumprod(1 - lam, dim=1)
        before = torch.cat([torch.ones_like(lam[:, :1]), survive[:, :-1]], dim=1)
        return torch.cat([lam * before, survive[:, -1:]], dim=1)

    def masked_logits_steps(self, tokens, pad):
        """-> ([반복별 (B, L, V) 로짓], (B, T) 멈춤 분포)."""
        states = self.encode_steps(tokens, pad)
        return [self.head(s[:, 1:]) for s in states], self.exit_distribution(states)
