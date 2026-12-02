"""Ouro 1단계 손실(식 4): 시퀀스마다 Σ_t p(t)·L(t) - β·H(p)."""

import torch
import torch.nn.functional as F


def sequence_ce(logits, target):
    """(B, L, V), (B, L) -> (B,) 시퀀스마다 가린 자리 평균 교차 엔트로피."""
    ce = F.cross_entropy(logits.float().transpose(1, 2), target, ignore_index=-100, reduction="none")
    used = (target != -100).float()
    return (ce * used).sum(1) / used.sum(1).clamp(min=1)


def exit_loss(steps, exit_p, target, beta, reduction="mean"):
    """reduction="sum" 은 시퀀스 손실의 합(분산 학습에서 전체 시퀀스 수로 나눈다, loopdist.dist.normalize)."""
    per_step = torch.stack([sequence_ce(s, target) for s in steps], dim=1)
    entropy = -(exit_p * torch.log(exit_p.clamp(min=1e-8))).sum(1)
    per_seq = (exit_p * per_step).sum(1) - beta * entropy
    return per_seq.sum() if reduction == "sum" else per_seq.mean()
