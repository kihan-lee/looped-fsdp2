"""루프 트랜스포머 사전학습의 분산 학습. PyTorch 2.x 의 DeviceMesh + FSDP2(fully_shard) + 분산 체크포인트(DCP).
torchrun(Kubeflow Trainer v2 의 torch-distributed 런타임)이 준 환경 변수를 읽는다. 한 프로세스면 아무것도 바꾸지 않는다.

- 메시: 1차원 `dp` 메시(init_device_mesh). 파라미터, 기울기, 옵티마이저 상태를 rank 마다 나눠 갖는다(ZeRO-3)
- 나누기 단위: 트랜스포머 층마다 fully_shard, 마지막으로 뿌리(Steps). 루프 구조는 같은 층을 여러 번 부르는데, FSDP2 는 부를
  때마다 모으고 다시 나눈다. 1-프로세스와 기울기가 같다(tests/test_dist.py)
- 혼합 정밀도: GPU 에서는 MixedPrecisionPolicy(계산 bf16, 기울기 모으기 fp32). autocast 는 1-프로세스 경로에서만 쓴다
- 배치: 길이순 배치 목록(모든 rank 가 같은 시드, 같은 순서)을 rank 마다 겹치지 않게 나눈다. step 수가 rank 마다 같아야
  집합 통신이 멈추지 않으므로 world 의 배수로 자른다
- 손실: 길이순 배치라 rank 마다 시퀀스 수가 다르다. 시퀀스 손실의 합에 world / 전체 시퀀스 수를 곱하면, FSDP 가 기울기를
  world 로 평균할 때 전체 시퀀스 평균의 기울기가 된다(normalize)
- 체크포인트: 가중치와 옵티마이저는 DCP 로 저장한다. 나눠 가진 그대로 저장하고, 다른 world 크기로 다시 읽을 수 있다.
  step, 스케줄, 난수, 남은 배치는 rank 별 작은 파일이다(world 가 바뀌면 배치 순서는 새로 섞는다). 학습이 끝나면 마지막
  저장본을 남기고, rank 0 이 그것을 나누지 않은 새 모델에 통신 없이 읽는다(load_weights)
- 백엔드: rank 수만큼 GPU 가 보이면 nccl, 아니면 gloo(공유 GPU 하나를 나눠 쓰거나 CPU 시험). NCCL 은 한 GPU 에 rank 둘을
  허용하지 않는다. DIST_BACKEND 로 바꿀 수 있다
"""

import glob
import os
from dataclasses import dataclass

import torch
import torch.distributed as tdist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


@dataclass(frozen=True)
class Dist:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    backend: str = "none"
    mesh: object = None

    @property
    def main(self):
        return self.rank == 0

    @property
    def sharded(self):
        return self.world > 1


def setup():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return Dist()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    per_node = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    gpus = torch.cuda.device_count()
    backend = os.environ.get("DIST_BACKEND") or ("nccl" if gpus >= per_node > 0 else "gloo")
    if backend == "nccl":
        torch.cuda.set_device(local)
        tdist.init_process_group(backend, device_id=torch.device(f"cuda:{local}"))
        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("dp",))
    else:
        # gloo 로 한 GPU 를 나눠 쓸 때도 메시의 장치는 GPU 여야 한다. FSDP2 는 파라미터를 메시 장치로 옮기므로 CPU 메시면
        # 파라미터가 CPU 로 가 GPU 입력과 어긋난다(공유 GPU 의 TrainJob 에서 겪음). 만든 gloo 그룹으로 메시를 만든다
        tdist.init_process_group(backend)
        kind = "cuda" if torch.cuda.is_available() else "cpu"
        mesh = DeviceMesh.from_group(tdist.group.WORLD, kind, mesh_dim_names=("dp",))
    return Dist(tdist.get_rank(), world, local, backend, mesh)


def from_group(rank, world, backend="gloo"):
    """이미 만든 프로세스 그룹(시험)에서 Dist 를 만든다."""
    kind = "cuda" if torch.cuda.is_available() else "cpu"
    return Dist(rank, world, rank, backend, DeviceMesh.from_group(tdist.group.WORLD, kind, mesh_dim_names=("dp",)))


def device_of(dist):
    if dist.backend == "nccl":
        return torch.device(f"cuda:{dist.local_rank}")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Steps(nn.Module):
    """FSDP2 는 뿌리 모듈의 forward 에 훅을 단다. 사전학습이 부르는 masked_logits_steps 를 forward 로 감싼다."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, tokens, pad):
        return self.encoder.masked_logits_steps(tokens, pad)


def shard_model(encoder, dist, device):
    """world 1 이면 None. 아니면 층마다, 그리고 뿌리에 fully_shard 한 Steps. encoder 의 파라미터가 DTensor 로 바뀐다."""
    if not dist.sharded:
        return None
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
        if device.type == "cuda" else MixedPrecisionPolicy()
    root = Steps(encoder)
    for layer in encoder.encoder.layers:
        fully_shard(layer, mesh=dist.mesh, mp_policy=policy)
    fully_shard(root, mesh=dist.mesh, mp_policy=policy)
    return root


def shard(batches, dist):
    if not dist.sharded:
        return batches
    n = len(batches) // dist.world * dist.world
    return batches[dist.rank:n:dist.world]


def all_sum(value, dist, device):
    if not dist.sharded:
        return value
    t = torch.tensor(float(value), device=device if dist.backend == "nccl" else "cpu", dtype=torch.float64)
    tdist.all_reduce(t)
    return float(t)


def normalize(loss_sum, count, dist, device):
    """시퀀스 손실의 합 -> 전체 시퀀스 평균의 기울기를 주는 이 rank 의 손실."""
    if not dist.sharded:
        return loss_sum / max(1, count)
    return loss_sum * dist.world / max(1.0, all_sum(count, dist, device))


def save_checkpoint(folder, step, encoder, optimizer, train_state, dist):
    """folder/step_{step:07d}/ 에 DCP(가중치, 옵티마이저)와 rank 별 학습 상태를 쓴다."""
    path = os.path.join(folder, f"step_{step:07d}")
    model_sd, optim_sd = get_state_dict(encoder, optimizer)
    dcp.save({"model": model_sd, "optim": optim_sd}, checkpoint_id=path)
    torch.save({**train_state, "world": dist.world}, os.path.join(path, f"train_rank{dist.rank}.pt"))
    barrier(dist)
    return path


def latest_checkpoint(folder):
    found = sorted(p for p in glob.glob(os.path.join(folder, "step_*")) if os.path.exists(os.path.join(p, ".metadata")))
    return found[-1] if found else None


def load_checkpoint(path, encoder, optimizer, dist):
    """가중치와 옵티마이저를 지금 world 크기에 맞게 다시 나눠 읽는다. -> 이 rank 의 학습 상태(없으면 rank 0 것)."""
    model_sd, optim_sd = get_state_dict(encoder, optimizer)
    state = {"model": model_sd, "optim": optim_sd}
    dcp.load(state, checkpoint_id=path)
    set_state_dict(encoder, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    mine = os.path.join(path, f"train_rank{dist.rank}.pt")
    return torch.load(mine if os.path.exists(mine) else os.path.join(path, "train_rank0.pt"), weights_only=False)


def load_weights(path, encoder):
    """DCP 저장본의 가중치를 나누지 않은 모델에 통신 없이 읽는다(rank 0 혼자, 프로세스 그룹이 있어도 no_dist).
    나눠 가진 가중치를 한 rank 에 모을 때 집합 통신 대신 이 길을 쓴다. 한 GPU 를 rank 둘이 gloo 로 나눠 쓰면
    get_model_state_dict(full_state_dict=True, cpu_offload=True) 가 두 rank 모두 세그폴트로 죽었다(공유 GPU 의 TrainJob)."""
    state = {"model": encoder.state_dict()}
    dcp.load(state, checkpoint_id=path, no_dist=True)
    encoder.load_state_dict(state["model"])
    return encoder


def barrier(dist):
    if dist.sharded:
        tdist.barrier()


def cleanup(dist):
    if dist.sharded and tdist.is_initialized():
        tdist.destroy_process_group()
