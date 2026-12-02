"""분산 사전학습(loopdist.dist: DeviceMesh + FSDP2 + DCP). CPU gloo 로 rank 두 개를 띄워 한 프로세스와 견준다.

1. 배치 나누기: 겹치지 않고 rank 마다 step 수가 같다
2. 기울기: 같은 층을 네 번 쓰는 루프 구조를 층마다 fully_shard 해도, rank 마다 시퀀스 수가 달라도(11개, 19개) 30개 한
   프로세스 기울기와 같다. rank 평균을 그대로 평균하면 다르다(정규화가 필요하다)
3. 이어 학습(한 프로세스): DCP 로 저장하고 멈췄다가 이어 학습한 가중치가 한 번에 학습한 것과 같다
4. world 바꿔 이어 학습: 두 rank 가 나눠 저장한 DCP 를 한 프로세스가 읽으면 두 rank 의 가중치와 같다
5. 끝까지: 두 rank 로 pretrain 을 돌리면 학습이 되고, rank 0 이 마지막 저장본을 통신 없이 읽는다
6. torchrun 과 같은 환경 변수로 벤치(main)가 world 1, 2 에서 끝까지 돈다
"""

import json
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as tdist
import torch.multiprocessing as mp

from loopdist import dist as pdist
from loopdist.data import make_dataset, mask_tokens, to_batch
from loopdist.losses import exit_loss
from loopdist.model import LoopedEncoder
from loopdist.train import main, pretrain

CPU = torch.device("cpu")
CFG = {"steps": 12, "token_budget": 64, "lr": 1e-3, "weight_decay": 0.0, "mask_rate": 0.3, "exit_beta": 0.05}
VOCAB = 16


def model(seed=0):
    torch.manual_seed(seed)
    return LoopedEncoder(VOCAB, dim=16, layers=1, heads=2, loops=3)


def data():
    return make_dataset(200, VOCAB, max_len=6, seed=0)


def group(rank, world, init):
    tdist.init_process_group("gloo", init_method=f"file://{init}", rank=rank, world_size=world)
    return pdist.from_group(rank, world)


def test_shard_covers_without_overlap():
    batches = [np.array([i]) for i in range(11)]
    shards = [pdist.shard(batches, pdist.Dist(r, 3, r, "gloo")) for r in range(3)]
    assert [len(s) for s in shards] == [3, 3, 3]
    assert sorted(int(b[0]) for s in shards for b in s) == list(range(9))
    assert pdist.shard(batches, pdist.Dist()) is batches


def batch_of(n=30):
    tokens, pad = to_batch(data(), np.arange(n), CPU)
    masked, target = mask_tokens(tokens, pad, 0.5, model().mask_id, torch.Generator().manual_seed(3))
    return masked, pad, target


def grad_worker(rank, world, init, tensors, out, naive):
    dist = group(rank, world, init)
    m = model(0)
    root = pdist.shard_model(m, dist, CPU)
    masked, pad, target = tensors
    lo, hi = [(0, 11), (11, 30)][rank]
    steps, p = root(masked[lo:hi], pad[lo:hi])
    if naive:
        loss = exit_loss(steps, p, target[lo:hi], 0.05)
    else:
        loss = pdist.normalize(exit_loss(steps, p, target[lo:hi], 0.05, "sum"), hi - lo, dist, CPU)
    loss.backward()
    full = {n: q.grad.full_tensor() for n, q in m.named_parameters() if q.grad is not None}
    if rank == 0:
        torch.save(full, out)
    tdist.destroy_process_group()


def spawn_grads(tmp_path, tensors, naive):
    out = tmp_path / f"g{naive}.pt"
    mp.spawn(grad_worker, args=(2, str(tmp_path / f"init{naive}"), tensors, str(out), naive), nprocs=2, join=True)
    return torch.load(out)


def test_fsdp_gradient_equals_single_process(tmp_path):
    tensors = batch_of()
    masked, pad, target = tensors
    single = model(0)
    steps, p = single.masked_logits_steps(masked, pad)
    exit_loss(steps, p, target, 0.05).backward()
    want = {n: q.grad for n, q in single.named_parameters() if q.grad is not None}
    got = spawn_grads(tmp_path, tensors, naive=False)
    assert set(got) == set(want)
    for name in want:
        assert torch.allclose(got[name], want[name], atol=1e-6, rtol=1e-5), name
    naive = spawn_grads(tmp_path, tensors, naive=True)
    assert not all(torch.allclose(naive[n], want[n], atol=1e-6, rtol=1e-5) for n in want)


def test_resume_matches_continuous(tmp_path):
    d, rows = data(), np.arange(200)
    once = model(0)
    pretrain(once, d, rows, CFG, CPU, 7, log=lambda *a: None)
    ck = {"path": str(tmp_path / "ck"), "every": 4}
    pretrain(model(0), d, rows, CFG, CPU, 7, checkpoint=ck, stop_at=6, log=lambda *a: None)
    assert pdist.latest_checkpoint(ck["path"]).endswith("step_0000006")
    resumed = model(1)
    pretrain(resumed, d, rows, CFG, CPU, 7, checkpoint=ck, log=lambda *a: None)
    for name, value in once.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name]), name


def save_worker(rank, world, init, ck, out):
    dist = group(rank, world, init)
    path = pretrain(model(0), data(), np.arange(200), CFG, CPU, 7, dist, checkpoint={"path": ck, "every": 100},
                    stop_at=6, log=lambda *a: None)
    if rank == 0:
        torch.save(pdist.load_weights(path, model(5)).state_dict(), out)
    tdist.destroy_process_group()


def test_world_change_resume(tmp_path):
    ck, out = str(tmp_path / "ck2"), str(tmp_path / "full.pt")
    mp.spawn(save_worker, args=(2, str(tmp_path / "init"), ck, out), nprocs=2, join=True)
    gathered = torch.load(out)
    fresh = model(1)
    optimizer = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    state = pdist.load_checkpoint(pdist.latest_checkpoint(ck), fresh, optimizer, pdist.Dist())
    assert state["step"] == 6 and state["world"] == 2
    for name, value in fresh.state_dict().items():
        assert torch.equal(value, gathered[name]), name
    assert len(optimizer.state) > 0


def pretrain_worker(rank, world, init, out):
    dist = group(rank, world, init)
    path = pretrain(model(rank), data(), np.arange(200), CFG, CPU, 7, dist, checkpoint={"path": f"{out}.ck", "every": 100},
                    log=lambda *a: None)
    assert path.endswith("step_0000012")
    if rank == 0:
        torch.save(pdist.load_weights(path, model(9)).state_dict(), out)
    tdist.destroy_process_group()


def test_two_ranks_train(tmp_path):
    out = str(tmp_path / "w.pt")
    mp.spawn(pretrain_worker, args=(2, str(tmp_path / "init"), out), nprocs=2, join=True)
    trained, start = torch.load(out), model(0).state_dict()
    assert any(not torch.equal(trained[n], start[n]) for n in start)


def test_sharded_needs_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        pretrain(model(0), data(), np.arange(200), CFG, CPU, 7, pdist.Dist(0, 2, 0, "gloo"))


ARGS = ["--steps", "6", "--people", "300", "--vocab", "16", "--dim", "16", "--heads", "2", "--loops", "3",
        "--token-budget", "64", "--ckpt-every", "4"]


def bench_worker(rank, world, port, out):
    os.environ.update({"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": str(rank),
                       "LOCAL_WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                       "DIST_BACKEND": "gloo"})
    main([*ARGS, "--out", out])


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("world", [1, 2])
def test_bench_runs(tmp_path, monkeypatch, world):
    out = str(tmp_path / "bench")
    if world == 1:
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        main([*ARGS, "--out", out])
    else:
        mp.spawn(bench_worker, args=(world, free_port(), out), nprocs=world, join=True)
    report = json.loads((tmp_path / "bench" / f"bench_w{world}.json").read_text())
    assert report["world"] == world and report["steps"] == 6 and report["val_loss"] > 0
    assert len(report["peak_gpu_mb_per_rank"]) == world
