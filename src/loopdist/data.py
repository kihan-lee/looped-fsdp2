"""합성 데이터: 길이가 제각각인 토큰 시퀀스. 길이순 배치, 마스크.

시퀀스는 1차원 토큰 배열과 offsets 로 둔다(시퀀스 r 은 tokens[offsets[r]:offsets[r+1]]). 0 은 패딩이다.
토큰은 작은 마르코프 체인에서 뽑아 가린 자리를 앞뒤로 맞힐 수 있게 한다(학습이 실제로 되는지 볼 수 있게).
"""

import numpy as np
import torch

PAD = 0


def make_dataset(n, vocab, max_len=32, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, max_len + 1, size=n)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    step = rng.integers(1, 4, size=vocab)  # 토큰 t 다음은 대개 t + step[t]
    tokens = np.zeros(offsets[-1], dtype=np.int64)
    for r in range(n):
        t = int(rng.integers(1, vocab + 1))
        for i in range(offsets[r], offsets[r + 1]):
            tokens[i] = t
            t = (t - 1 + int(step[t - 1]) if rng.random() < 0.9 else int(rng.integers(0, vocab))) % vocab + 1
    return {"offsets": offsets, "tokens": tokens}


def length_batches(lengths, rows, budget, rng=None):
    """rows 를 길이순으로 묶은 배치 목록. 배치의 (시퀀스 수 x 가장 긴 길이 + 1) 이 budget 을 넘지 않는다."""
    order = rows[np.argsort(lengths[rows], kind="stable")]
    batches, start = [], 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end - start + 1) * (int(lengths[order[end]]) + 1) <= budget:
            end += 1
        batches.append(order[start:end])
        start = end
    if rng is not None:
        rng.shuffle(batches)
    return batches


def to_batch(data, rows, device):
    offsets, tokens = data["offsets"], data["tokens"]
    length = max(1, int((offsets[rows + 1] - offsets[rows]).max()))
    out = np.zeros((len(rows), length), dtype=np.int64)
    for i, r in enumerate(rows):
        seq = tokens[offsets[r]:offsets[r + 1]]
        out[i, :len(seq)] = seq
    t = torch.as_tensor(out, device=device)
    return t, t == PAD


def mask_tokens(tokens, pad, rate, mask_id, generator):
    """-> (가린 입력, 정답(가리지 않은 자리는 -100)). 시퀀스마다 적어도 한 자리는 가린다."""
    noise = torch.rand(tokens.shape, generator=generator, device=tokens.device)
    noise = noise.masked_fill(pad, 2.0)
    chosen = noise < rate
    first = noise.argmin(1)
    chosen[torch.arange(len(tokens), device=tokens.device), first] = True
    chosen &= ~pad
    target = torch.where(chosen, tokens, torch.full_like(tokens, -100))
    return tokens.masked_fill(chosen, mask_id), target
