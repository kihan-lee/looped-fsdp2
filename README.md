# loopdist

루프 트랜스포머 인코더(Ouro, arXiv 2510.25741 방식: 같은 층 묶음을 여러 번 다시 쓰고 반복마다 멈춤 게이트를 둔다)의 마스크 예측 사전학습을 PyTorch 2.x 분산 학습으로 돌리는 작은 저장소. 데이터는 합성 시퀀스다.

## 구성

| 부분 | 쓴 것 |
|---|---|
| 프로세스 묶음 | DeviceMesh(1차원 `dp`) |
| 나누기 | FSDP2 `fully_shard`, 트랜스포머 층마다 + 뿌리(ZeRO-3). 파라미터, 기울기, 옵티마이저 상태를 rank 마다 나눠 갖는다 |
| 혼합 정밀도 | GPU 에서 `MixedPrecisionPolicy`(bf16 계산, fp32 기울기 모으기) |
| 체크포인트 | 분산 체크포인트(DCP). 나눈 그대로 저장하고, 다른 world 크기로 다시 나눠 읽는다 |
| 실행 | torchrun, Kubeflow Trainer v2 `TrainJob`(`k8s/trainjob.yaml`) |

## 맞는지 본 것 (`tests/test_dist.py`, CPU gloo 2 rank)

- 같은 층을 여러 번 쓰는 루프 구조를 층마다 나눠도 기울기가 한 프로세스와 같다
- 길이순 배치라 rank 마다 시퀀스 수가 다르다. 시퀀스 손실의 합을 전체 시퀀스 수로 나누지 않으면(rank 평균의 평균) 기울기가 틀어진다
- DCP 로 저장하고 이어 학습한 가중치가 한 번에 학습한 것과 비트 단위로 같다
- 2 rank 가 나눠 저장한 것을 1 프로세스가 가중치와 옵티마이저 상태까지 읽는다

```
pip install -e '.[test]'
pytest -q
```

## 돌리기

```
python -m loopdist.train --steps 2000 --out runs/w1
torchrun --nproc-per-node 2 -m loopdist.train --steps 2000 --out runs/w2
```

`runs/w*/bench_w*.json` 에 처리량(step/초), rank 당 GPU 최대 할당, 검증 손실이 남는다. GPU 가 rank 수만큼 보이면 NCCL, 아니면 gloo 다.

## GPU 하나를 rank 둘이 나눠 쓰는 클러스터에서 겪은 것

로컬 CPU 시험은 모두 통과했는데 공유 GPU 의 TrainJob 에서 두 번 깨졌다.

1. NCCL 은 한 GPU 에 rank 둘을 허용하지 않아 gloo 를 쓴다. 이때 CPU 메시를 만들면 FSDP2 가 파라미터를 메시 장치(CPU)로 옮겨 GPU 입력과 어긋난다. 만든 gloo 그룹에서 GPU 장치의 메시를 만든다(`DeviceMesh.from_group`)
2. 학습 뒤 `get_model_state_dict(full_state_dict=True, cpu_offload=True)` 로 가중치를 모으다 두 rank 가 세그폴트로 죽었다(gloo + CUDA). 마지막 DCP 저장본을 rank 0 이 통신 없이(`dcp.load(no_dist=True)`) 나누지 않은 모델에 읽는다
3. 실패한 파드를 JobSet 이 지워 로그가 사라졌다. torchrun `--log-dir --tee 3` 으로 rank 별 출력을 파일로 남기고 진입 함수에 `@record` 를 붙인 뒤에야 원인이 보였다
4. 같은 GPU 를 나눠 쓰는 gloo 2 rank 는 한 프로세스보다 느리다(층을 부를 때마다 모으기, 흩기가 GPU -> CPU -> GPU). 확장 효율은 GPU 두 장 이상과 NCCL 로 잰다

## 남은 것

- GPU 두 장 이상, NCCL 에서 1 장 대비 처리량, 통신 비중, rank 당 메모리
- 더 큰 모델에서 층마다 나누기와 뿌리만 나누기, `reshard_after_forward` 비교
