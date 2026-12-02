"""마스크 예측 사전학습과 분산 벤치. torchrun 으로 띄우면 rank 마다 이 모듈이 돈다.

    python -m loopdist.train --steps 200                                # 한 프로세스
    torchrun --nproc-per-node 2 -m loopdist.train --steps 200 --out runs/w2   # 두 프로세스(GPU 가 rank 수만큼 있으면 NCCL)

같은 step 수, 같은 전체 배치(rank 당 token_budget / world)로 world 를 바꿔 처리량, rank 당 GPU 메모리, 검증 손실을 견준다.
결과 {out}/bench_w{world}.json.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.distributed.elastic.multiprocessing.errors import record

from loopdist.data import length_batches, make_dataset, mask_tokens, to_batch
from loopdist.dist import (Dist, cleanup, device_of, latest_checkpoint, load_checkpoint, load_weights, normalize,
                           save_checkpoint, setup, shard, shard_model)
from loopdist.losses import exit_loss
from loopdist.model import LoopedEncoder


def schedule(optimizer, steps, warmup_share=0.05):
    warmup = max(1, int(steps * warmup_share))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else
        0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))


def found_at(found, step):
    return bool(found) and found.endswith(f"step_{step:07d}")


def pretrain(model, data, rows, cfg, device, seed, dist=None, checkpoint=None, stop_at=None, log=print):
    """dist 가 world 2 이상이면 FSDP2 로 나눠 돈다: rank 마다 배치를 나누고 rank 당 token_budget 을 world 로 나눠 전체 배치를
    한 프로세스 때와 맞춘다. checkpoint {"path", "every"}: DCP 로 저장하고 폴더에 저장본이 있으면 이어 학습한다(다른 world
    크기에서도). 나눠 돌 때는 checkpoint 가 꼭 있어야 하고, 끝나면 마지막 저장본 경로를 돌려준다(rank 0 이 load_weights 로
    나누지 않은 모델에 읽는다). 한 프로세스면 None."""
    dist = dist or Dist()
    if dist.sharded and not checkpoint:
        raise ValueError("나눠 돌 때는 checkpoint 폴더가 필요하다(마지막 저장본으로 가중치를 모은다)")
    net = shard_model(model, dist, device)  # 옵티마이저보다 먼저(파라미터가 DTensor 로 바뀐다)
    rng = np.random.default_rng(seed)  # 배치 순서는 모든 rank 가 같아야 겹치지 않게 나뉜다
    generator = torch.Generator(device=device).manual_seed(seed + dist.rank)  # 가리는 자리는 rank 마다 다르게
    lengths = np.diff(data["offsets"])
    budget = cfg["token_budget"] // dist.world
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = schedule(optimizer, cfg["steps"])
    autocast = device.type == "cuda" and not dist.sharded  # 나눠 돌 때는 FSDP2 의 MixedPrecisionPolicy
    step, batches = 0, []
    folder = checkpoint["path"] if checkpoint else None
    found = latest_checkpoint(folder) if folder else None
    if found:
        state = load_checkpoint(found, model, optimizer, dist)
        sched.load_state_dict(state["sched"])
        step = state["step"]
        if state["world"] == dist.world:
            rng.bit_generator.state = state["rng"]
            generator.set_state(state["generator"].cpu())
            batches = state["batches"]
        else:  # rank 마다 남은 배치를 다른 world 로 옮길 수 없다. 이 바퀴는 새로 섞는다
            rng = np.random.default_rng(seed + step)
        if dist.main:
            log(f"resume step {step} from {found} world {state['world']} -> {dist.world}")

    def save():
        return save_checkpoint(folder, step, model, optimizer,
                               {"sched": sched.state_dict(), "rng": rng.bit_generator.state,
                                "generator": generator.get_state(), "step": step, "batches": batches}, dist)

    model.train()
    while step < cfg["steps"]:
        if folder and step and not found_at(found, step) and (step % int(checkpoint["every"]) == 0 or step == stop_at):
            save()
        if step == stop_at:
            return latest_checkpoint(folder) if dist.sharded else None
        if not batches:
            batches = shard(length_batches(lengths, rows, budget, rng), dist)
        tokens, pad = to_batch(data, batches.pop(), device)
        masked, target = mask_tokens(tokens, pad, cfg["mask_rate"], model.mask_id, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            steps, exit_p = (net or model.masked_logits_steps)(masked, pad)
        if model.gate is None:
            steps, exit_p = steps[-1:], torch.ones(len(tokens), 1, device=device)
        if dist.sharded:
            loss = normalize(exit_loss(steps, exit_p.float(), target, cfg["exit_beta"], "sum"), len(tokens), dist, device)
        else:
            loss = exit_loss(steps, exit_p, target, cfg["exit_beta"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sched.step()
        if dist.main and (step % 100 == 0 or step == cfg["steps"] - 1):
            log(f"step {step} loss {float(loss.detach()):.4f}")
        step += 1
    if dist.sharded:
        return latest_checkpoint(folder) if found_at(latest_checkpoint(folder), step) else save()
    return None


@torch.no_grad()
def masked_loss(model, data, rows, cfg, device, seed=0):
    """고정 시드로 가린 자리의 시퀀스 평균 손실(exit_loss 와 같은 꼴)."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    lengths = np.diff(data["offsets"])
    total, count = 0.0, 0
    for batch in length_batches(lengths, rows, cfg["token_budget"]):
        tokens, pad = to_batch(data, batch, device)
        masked, target = mask_tokens(tokens, pad, cfg["mask_rate"], model.mask_id, generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            steps, exit_p = model.masked_logits_steps(masked, pad)
        if model.gate is None:
            steps, exit_p = steps[-1:], torch.ones(len(tokens), 1, device=device)
        total += float(exit_loss(steps, exit_p.float(), target, cfg["exit_beta"], "sum"))
        count += len(batch)
    return total / max(1, count)


def build(args, device):
    torch.manual_seed(args.seed)
    return LoopedEncoder(args.vocab, args.dim, args.layers, args.heads, args.loops, exit_gate=not args.no_gate).to(device)


@record  # 죽은 rank 의 원인을 torchrun 요약에 남긴다
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bench")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--people", type=int, default=200_000, help="합성 시퀀스 수")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--token-budget", type=int, default=65536, help="전체 배치 토큰(rank 당은 world 로 나눈다)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ckpt-every", type=int, default=500)
    args = ap.parse_args(argv)
    dist = setup()
    device = device_of(dist)
    os.makedirs(args.out, exist_ok=True)
    data = make_dataset(args.people, args.vocab, seed=0)
    rows = np.arange(len(data["offsets"]) - 1)
    train_rows, val_rows = rows[: int(len(rows) * 0.9)], rows[int(len(rows) * 0.9):]
    cfg = {"steps": args.steps, "token_budget": args.token_budget, "lr": args.lr, "weight_decay": 0.01,
           "mask_rate": 0.15, "exit_beta": 0.05}
    model = build(args, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    began = time.time()
    final = pretrain(model, data, train_rows, cfg, device, args.seed, dist,
                     checkpoint={"path": f"{args.out}/ckpt_w{dist.world}", "every": args.ckpt_every})
    seconds = time.time() - began
    peak = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1) if device.type == "cuda" else 0.0
    peaks = [peak]
    if dist.sharded:
        peaks = [None] * dist.world
        torch.distributed.all_gather_object(peaks, peak)
    if dist.main:
        if dist.sharded:
            model = load_weights(final, build(args, device))
        report = {"world": dist.world, "backend": dist.backend, "steps": args.steps, "global_token_budget": args.token_budget,
                  "pretrain_seconds": round(seconds, 1), "steps_per_second": round(args.steps / seconds, 3),
                  "peak_gpu_mb_per_rank": peaks, "val_loss": round(masked_loss(model, data, val_rows[:20000], cfg, device), 5),
                  "model": {k: getattr(args, k) for k in ("vocab", "dim", "layers", "heads", "loops", "no_gate")}}
        with open(f"{args.out}/bench_w{dist.world}.json", "w") as h:
            json.dump(report, h, indent=1)
        print("BENCH", json.dumps(report))
    cleanup(dist)


if __name__ == "__main__":
    main()
