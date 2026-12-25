# collision-avoidance-assist

카메라 한 대로 앞에 있는 차와 보행자까지의 거리를 추정해 긴급 제동을 판단하는 프로젝트다. LiDAR나 radar 없이 이미지만 쓴다. 거리 추정 모델의 정확도와 추론 지연(카메라 사진 한 장을 받아 거리를 내놓기까지 걸리는 시간)이 차량 속도별 충돌 위험을 어떻게 바꾸는지 KITTI 실제 주행 데이터로 측정했고, 주행 시뮬레이터에서 같은 pipeline이 스스로 제동하는지 확인했다. 시뮬레이터에서 제동하는 모습은 [영상](https://youtu.be/StLNA_OEqFs)으로 볼 수 있다.

## 문제 정의

차가 멈추는 데 필요한 거리는 두 부분으로 나뉜다.

- 반응 거리 = 속도 × 지연 시간. 위험을 알아차리고 브레이크가 걸리기 전까지 그대로 달리는 거리다.
- 제동 거리 = 속도² ÷ (2 × 감속도). 브레이크가 걸린 뒤 멈출 때까지 미끄러지는 거리다. 감속도는 마른 노면의 급제동 수준인 7 m/s²로 둔다.

![속도별 정지 거리](figures/stopping_distance.png)

카메라 기반 시스템에서 지연 시간은 모델 추론 시간이 차지한다. 거리 추정이 틀리면 브레이크를 늦게 밟는다. 그래서 "정확하지만 느린 모델"과 "덜 정확하지만 빠른 모델" 중 어느 쪽이 실제로 더 안전한지는 계산해 봐야 알 수 있다. 이 프로젝트는 그 질문에 숫자로 답한다.

## 파이프라인

```
카메라 이미지 ─▶ detector ─▶ 차·보행자 box ─▶ 거리 추정 모델 ─▶ 제동 판단
               (어디에 무엇이)                 (몇 m 앞인가)
```

### Detector

COCO 데이터셋으로 학습된 공개 모델 세 개를 그대로 쓴다. COCO의 car, truck, bus는 차로, person은 보행자로 본다.

| Detector | 구조 | 특징 |
| --- | --- | --- |
| Faster R-CNN ResNet50-FPN v2 | 2-stage | 후보 영역을 먼저 뽑고 다시 분류해서 느리지만 꼼꼼하다 |
| YOLO11s | 1-stage | 한 번에 box와 class를 예측해서 가장 빠르다 |
| RT-DETR-L | Transformer | NMS(겹친 box를 지우는 후처리) 없이 box를 바로 내놓는다 |

Detector가 내는 box에는 0~1 사이 confidence score가 붙는다. 어느 score부터 믿을지(threshold)는 validation 데이터에서 정한다. 가장 낮은 threshold(0.05)에서 찾을 수 있는 대상의 95%를 유지하는 가장 높은 threshold를 detector와 종류(차, 보행자)마다 고른다. 처음에는 "대상의 95%를 찾는 threshold"로 정했지만 YOLO11과 RT-DETR은 어떤 threshold에서도 보행자를 95%까지 찾지 못해서, 각 detector의 최대치를 기준으로 하는 규칙으로 바꿨다. Precision 기준을 쓰지 않은 이유는 KITTI가 많이 가려진 차에 라벨을 붙이지 않아서, detector가 맞게 찾은 차도 오답으로 세어지기 때문이다.

### 거리 추정 모델

두 종류를 비교한다.

**Depth Anything V2 (공개 모델).** 이미지 전체의 픽셀마다 거리를 예측하는 monocular depth estimation 모델이다. 실외 장면에 맞춘 Metric Outdoor 버전의 Small, Base, Large 세 크기를 쓴다. 차·보행자의 거리는 box 가운데 절반 영역에 있는 depth 값의 median으로 읽는다.

**직접 학습한 DistanceNet.** box 하나를 입력으로 받아 그 물체까지의 거리만 예측하는 작은 모델이다([distance_model.py](distance_model.py)). 입력은 두 가지다.

- box를 잘라 96×96으로 줄인 이미지(crop)
- box의 위치와 크기 6개 값, 그리고 보행자인지 나타내는 값 1개

멀리 있는 물체일수록 box가 작고 화면 위쪽(지평선 근처)에 있다. 그래서 box 정보만으로도 거리를 꽤 맞힐 수 있고, crop 이미지는 같은 크기의 box라도 차종이나 각도가 다를 때 보정한다. crop을 처리하는 backbone으로 네 가지를 비교한다.

| 이름 | Backbone | 설명 |
| --- | --- | --- |
| `own_geometry` | 없음 | crop을 쓰지 않고 box 정보 7개 값만 쓰는 작은 MLP |
| `own_mobilenet` | MobileNetV3-Small | 휴대폰용으로 설계된 가벼운 CNN |
| `own_resnet18` | ResNet18 | 18층 ResNet |
| `own_resnet50` | ResNet50 | 50층 ResNet |

Backbone은 ImageNet pretrained weight에서 시작한다. 출력은 log(거리)이고 L1 loss로 학습한다. log를 쓰면 5m에서 1m 틀린 것과 50m에서 10m 틀린 것을 같은 크기의 실수로 다룬다. 차와 보행자를 한 모델로 같이 학습한다.

## 데이터

[KITTI 3D object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) training set 7,481장을 쓴다. 라벨의 3D box 중심까지의 앞뒤 거리(z)를 정답 거리로 본다. 대상은 차(Car)와 보행자(Pedestrian) 중 화면 밖으로 30% 넘게 잘리지 않고, 많이 가려지지 않은 것이다.

KITTI 이미지는 연속 주행 영상에서 뽑은 frame이라, 같은 주행(drive)의 앞뒤 frame은 거의 같은 장면이다. frame을 무작위로 나누면 test에 train과 거의 같은 이미지가 들어가 점수가 부풀려진다. 그래서 devkit의 mapping 파일로 frame마다 원래 drive를 찾고, drive 단위로 train, validation, test를 나눴다([splits.py](splits.py)).

| 구분 | Frame | Drive | 차 | 보행자 |
| --- | ---: | ---: | ---: | ---: |
| train | 5,286 | 92 | 14,079 | 2,517 |
| validation | 890 | 5 | 1,800 | 518 |
| test | 1,295 | 44 | 3,355 | 597 |

## 결과

모든 수치는 test set 기준이다. 지연 시간은 Apple M4 Pro의 GPU(MPS)에서 잰 median이다. 다른 작업이 함께 돌던 Mac에서 쟀기 때문에 Depth Anything 지연은 실행마다 크게 흔들렸다(Small 178~317 ms, Large 1,301~2,005 ms). 절대값보다 모델 간 크기 차이를 보는 용도로 읽어야 한다.

### 거리 정확도

정답 box를 넣었을 때의 평균 절대 오차(MAE)다.

| 모델 | 차 MAE | 보행자 MAE | 지연 |
| --- | ---: | ---: | ---: |
| Depth Anything Small | 4.51 m | 5.06 m | 190 ms |
| Depth Anything Base | 3.34 m | 6.03 m | 480 ms |
| Depth Anything Large | 2.64 m | 5.63 m | 1,301 ms |
| own_geometry | 1.85 m | 0.83 m | 1 ms |
| own_mobilenet | 1.83 m | 0.99 m | 4 ms |
| own_resnet18 | 1.66 m | 0.98 m | 3 ms |
| own_resnet50 | 1.65 m | 0.92 m | 5 ms |

직접 학습한 모델은 Depth Anything Large보다 오차가 작고 수백 배 빠르다. KITTI 한 데이터셋, 한 카메라에 맞춰 학습했기 때문이다. Depth Anything은 어떤 사진이든 처리하는 범용 모델이고, 우리 모델은 이 카메라 높이와 화각에서 box가 어디에 있으면 몇 m인지를 외운 모델이다. 다른 차량, 다른 카메라에서는 다시 학습해야 한다.

Depth Anything은 보행자를 실제보다 1~5m 멀게 잡는다(bias +0.9 ~ +4.9 m). 보행자 box는 폭이 좁아서 box 가운데 영역에 다리와 팔 사이로 보이는 배경이 섞이고, 그 영역의 median이 먼 쪽으로 끌려간다. 모델 자체의 한계와 box median으로 거리를 읽는 방식의 한계가 섞여 있다.

![거리별 오차](figures/depth_error_by_distance.png)

### Detector 성능

| Detector | 차 recall | 차 precision | 보행자 recall | 보행자 precision | 지연 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 87.3% | 82.0% | 73.9% | 67.3% | 141 ms |
| YOLO11s | 82.3% | 82.7% | 69.8% | 59.0% | 7 ms |
| RT-DETR-L | 85.9% | 86.1% | 79.7% | 27.7% | 34 ms |

Recall은 정답 대상 중 찾아낸 비율, precision은 detector가 그린 box 중 실제 대상과 겹친 비율이다. 정답 box와 IoU(두 box가 겹친 넓이 ÷ 합친 넓이)가 0.5 이상이면 찾은 것으로 본다.

보행자는 10m 안에서는 세 detector 모두 98%를 찾지만, 20m를 넘으면 절반도 찾지 못한다. 멀리 있는 사람은 화면에서 수십 픽셀밖에 되지 않는다.

![거리별 검출률](figures/detection_rate_by_distance.png)

### 안전성 시뮬레이션

측정한 오차 분포와 지연 분포를 Monte Carlo simulation(무작위 표본을 수만 번 뽑아 결과의 분포를 보는 방법)에 넣어 충돌률을 계산한다([safety_sim.py](safety_sim.py)). 한 번의 시행은 이렇게 진행된다.

1. 측정된 지연 분포에서 지연 시간을 하나 뽑는다. 차는 frame 하나를 처리하는 동안 그만큼 앞으로 간다.
2. 측정된 오차 분포에서 거리 오차를 하나 뽑아, 시스템이 보는 거리를 만든다.
3. 측정된 검출률로 detector가 대상을 놓치는 frame 수를 뽑는다.
4. 시스템이 본 거리가 제동 기준 거리 안으로 들어오면 브레이크를 밟는다. 제동 기준 거리는 최악 지연(p95 지연의 2배) 동안의 반응 거리와 제동 거리를 더하고, 오차 분포의 99번째 percentile만큼 여유를 둔 값이다.
5. 멈추지 못했으면 충돌 속도를 계산한다.

두 시나리오를 본다.

**멈춰 있는 차에 멀리서 다가가는 경우.** 기준 거리를 오차와 지연에 맞춰 잡았기 때문에 모든 모델의 충돌률이 1~1.3% 이하로 비슷하다. 차이는 브레이크를 밟기 시작해야 하는 거리에서 난다. 50 km/h에서 Depth Anything Large는 약 63m 앞에서 판단해야 하고, 우리 모델은 약 16m면 된다. Depth Anything Large는 60 km/h만 넘어도 KITTI 라벨이 있는 80m 밖에서 판단해야 해서, 그 거리의 정확도는 이 데이터로 검증할 수 없다.

![접근 시나리오](figures/safety_approach.png)

**차나 보행자가 갑자기 앞에 나타나는 경우(cut-in).** 대상이 일정 거리에서 갑자기 화면에 들어온다. 아래 그림은 50 km/h에서 충돌률을 5% 아래로 유지하려면 대상이 최소 몇 m 앞에서 나타나야 하는지 보여 준다. 낮을수록 좋다. "never"는 120m 안에서는 5% 아래로 내려가지 않는다는 뜻이다.

![detector를 붙인 안전성 결과](figures/safety_with_detectors.png)

| 거리 모델 | Detector | 차 | 보행자 |
| --- | --- | ---: | ---: |
| own (4종) | YOLO11s | 14.5 m | 14.5 m |
| own (4종) | RT-DETR-L | 15~15.5 m | 15.5~16 m |
| own (4종) | Faster R-CNN | 19 m | 21.5~22.5 m |
| Depth Anything Small | YOLO11s | 20.5 m | never |
| Depth Anything Large | 모든 detector | never | never |

갑자기 나타나는 상황에서는 보자마자 브레이크를 밟아야 하므로 거리 추정 정확도는 결과에 거의 영향을 주지 않는다. 정답 box를 쓰면 차와 보행자의 막대가 완전히 같은 것도 같은 이유다. 이 시나리오는 지연 시간과 검출률이 결정하고, 멀리서 다가가는 시나리오는 정확도가 결정한다.

보행자의 "never"는 일부가 데이터의 한계다. KITTI 보행자 라벨은 약 40m까지만 있어서, 멀리서 판단해야 하는 느린 모델에는 시뮬레이션이 가장 먼 라벨 보행자들의 낮은 검출률을 그대로 적용한다.

## 시뮬레이터 검증

KITTI는 이미 찍어 둔 사진이라, 모델이 브레이크를 밟았을 때 그다음 장면이 어떻게 바뀌는지는 볼 수 없다. 앞의 안전성 시뮬레이션도 측정한 오차와 지연을 숫자로 뽑아 계산한 것이다. 그래서 주행 시뮬레이터 [MetaDrive](https://github.com/metadriverse/metadrive)에 같은 pipeline을 넣고, 카메라 영상만 보고 스스로 제동하게 해 봤다. CARLA와 달리 Mac에서 GPU 서버 없이 돌아간다.

### 카메라와 라벨

시뮬레이터 카메라를 KITTI 카메라와 맞췄다([sim.py](sim.py)). 해상도 1242×375, focal length 721.5 px(가로 화각 약 81°), 도로에서 1.65 m 높이다.

정답 라벨은 사람이 그리지 않고 시뮬레이터에서 뽑는다. MetaDrive는 물체마다 다른 색으로 칠한 영상(instance mask)과 픽셀별 거리(depth)를 함께 준다. 물체 색이 칠해진 영역을 2D box로 쓰고, 시뮬레이터가 아는 실제 위치에서 거리를 읽는다. KITTI와 같은 기준으로, 화면 밖으로 30% 넘게 잘렸거나 더 가까운 물체나 언덕에 30% 넘게 가린 것은 뺀다.

MetaDrive의 기본 교통에는 보행자가 없다. 그래서 일부 시나리오는 걷거나 서 있는 사람을 차 앞쪽에 배치하고 한 번 더 주행했다.

### 데이터와 재학습

시나리오(무작위로 만든 지도 하나를 달리는 주행 한 번) 220개를 주행하며 0.5초마다 한 장씩 저장했고, 그중 90개는 보행자를 넣어 다시 주행했다([sim_dataset.py](sim_dataset.py)). KITTI를 drive 단위로 나눈 것과 같은 이유로 시나리오 단위로 나눴다.

| 구분 | 시나리오 | Frame | 차 | 보행자 |
| --- | ---: | ---: | ---: | ---: |
| train | 160 | 10,150 | 23,054 | 12,552 |
| validation | 20 | 1,500 | 3,091 | 2,450 |
| test | 40 | 2,799 | 6,634 | 3,732 |

KITTI로 학습한 `own_resnet18`을 그대로 쓰면 시뮬레이터에서는 거리를 크게 틀린다. 같은 구조를 시뮬레이터 train set으로 30 epoch 다시 학습했다. 아래는 시뮬레이터 test set에서 정답 box를 넣었을 때의 MAE다.

| 학습 데이터 | 차 MAE | 보행자 MAE |
| --- | ---: | ---: |
| KITTI | 8.20 m | 4.35 m |
| 시뮬레이터 | 0.36 m | 0.49 m |

KITTI로 학습한 모델은 차를 평균 8.2 m 가깝게 본다. 렌더링된 차의 생김새와 크기가 실제 사진과 달라서다. 시뮬레이터로 학습한 모델의 오차가 KITTI에서의 오차(1.66 m)보다 훨씬 작은 것은 모델이 좋아져서가 아니다. MetaDrive에는 차 모델이 5종쯤, 보행자 모델이 1종뿐이고 같은 모델이 train과 test에 모두 나온다. 현실보다 훨씬 쉬운 문제다.

### 스스로 제동하는 상황

직선 도로에서 여섯 가지 상황을 만들고, YOLO11s와 시뮬레이터로 학습한 `own_resnet18`이 카메라 영상만 보고 판단하게 했다([sim_demo.py](sim_demo.py)). 인식 결과는 실제로 걸린 처리 시간(약 10 ms)이 지난 뒤에야 쓸 수 있다. 내 차선 폭 안에 들어온 대상의 추정 거리가 제동 기준 거리(안전성 시뮬레이션과 같은 식에 10% 여유) 안이면 7 m/s²로 제동한다.

[![시뮬레이터 장면](figures/sim_demo.png)](https://youtu.be/StLNA_OEqFs)

전체 영상(43초): https://youtu.be/StLNA_OEqFs

| 상황 | 속도 | 결과 |
| --- | ---: | --- |
| 옆 차선 차가 끼어들어 멈춤 | 50 km/h | 3.1 m 앞에서 정지 |
| 사람이 차도로 걸어 들어옴 | 50 km/h | 정지 |
| 같은 차선 앞차가 급정거 | 50 km/h | 6~8 m 앞에서 정지 |
| 차선에 멈춰 선 차 | 70 km/h | 2.8 m 앞에서 정지 |
| 옆 차선 차와 길가의 사람을 지나침 | 50 km/h | 제동하지 않고 통과 |
| 끼어들기, 인식 결과를 1.3초 늦게 받음 | 50 km/h | 50 km/h로 충돌 |

마지막 줄은 같은 모델의 결과를 Depth Anything Large의 처리 시간만큼 늦게 전달한 것이다. 거리는 똑같이 정확하지만 차가 끼어든 것을 알았을 때는 이미 부딪힌 뒤다. KITTI 안전성 시뮬레이션에서 본 "갑자기 나타나는 상황은 지연 시간이 결정한다"는 결과가 영상으로도 확인된다.

처리 시간을 실행할 때마다 다시 재기 때문에 정지 거리는 실행마다 조금 달라진다.

### 시뮬레이터 검증의 한계

- **차의 움직임은 직접 계산.** 제동 상황에서는 내 차와 상대의 위치를 등감속 공식으로 계산하고, MetaDrive는 카메라 영상을 그리는 데만 쓴다. 타이어, 노면, 브레이크 응답 같은 차량 동역학은 들어 있지 않다.
- **1.3초 지연은 주입한 값.** 느린 쪽은 Depth Anything을 실제로 돌린 것이 아니라 같은 모델에 지연만 더했다.
- **직선 도로 가정.** 내 차선 안에 있는지를 화면 가운데 기준으로 판단하므로 곡선 도로에서는 맞지 않는다.
- **쉬운 시각 조건.** 낮, 맑은 날씨, 적은 종류의 차와 사람만 있다.

## 한계

- **KITTI에만 맞춘 모델.** 직접 학습한 모델은 KITTI 카메라의 높이와 화각을 외웠다. 다른 카메라에서는 다시 학습해야 한다.
- **차와 보행자만 다룸.** 벽, 낙하물처럼 detector가 모르는 장애물은 box가 없어서 거리를 잴 수 없다. Depth Anything처럼 픽셀마다 거리를 내는 모델은 이런 장애물도 볼 수 있지만 느리다.
- **정답 box로 학습.** 거리 모델은 KITTI 정답 box로 학습했다. Detector box는 정답보다 조금 어긋나 있어서, 같은 대상에 대해 오차가 0.1~0.4m 늘었다.
- **검출 실패를 독립 사건으로 가정.** 시뮬레이션은 frame마다 놓칠 확률이 독립이라고 본다. 실제로는 한 번 놓친 대상(멀거나 가려진 대상)을 다음 frame에서도 놓칠 가능성이 높아서, 실제 위험은 시뮬레이션보다 크다.
- **지연 측정 환경.** Mac 한 대에서, 다른 작업과 함께 쟀다. 차량용 컴퓨터(NVIDIA Jetson, DRIVE Orin 등)에서는 숫자가 다르다.
- **카메라 frame rate 무시.** 다음 frame은 이전 frame 처리가 끝나는 즉시 들어온다고 가정했다. 실제 카메라는 고정된 주기(KITTI는 10Hz)로 frame을 보낸다.

## 이후 과제

- **두 경로 구조.** 빠른 경로(detector + 직접 학습한 모델)가 차와 보행자를 매 frame 처리하고, 느린 경로(Depth Anything)가 detector가 모르는 장애물을 몇 frame에 한 번 확인한다. 두 경로가 GPU 하나를 나눠 쓸 때 빠른 경로의 마감 시간(deadline)을 지키도록 scheduling하는 문제가 된다.
- **통제된 지연 측정.** 다른 작업을 끈 상태에서 CPU와 NVIDIA GPU(TensorRT)로 다시 잰다.
- **Detector box로 거리 모델 학습.** 정답 box와 detector box의 차이를 학습 단계에서 반영한다.
- **보행자 depth 읽는 방식 개선.** box 안의 median 대신 가까운 쪽 percentile을 써서 배경이 섞이는 문제를 줄인다.

## 재현 방법

### 개발 환경

Nix flake로 Python 3.12, uv, ruff를 고정하고, Python 패키지는 `uv.lock`으로 고정한다. 아래 명령은 모두 `nix develop` shell 안에서 실행한다(direnv가 있으면 `direnv allow`).

```sh
nix develop
uv sync
```

### 데이터와 weight

[KITTI 3D object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) 페이지에서 left color images, training labels, camera calibration, object development kit을 받아(로그인 필요) 아래 구조로 푼다.

```
data/kitti/training/{image_2,label_2,calib}
data/kitti/devkit/mapping
```

YOLO11과 RT-DETR weight는 Ultralytics release의 `yolo11s.pt`, `rtdetr-l.pt`를 `checkpoints/`에 둔다. Depth Anything V2와 Faster R-CNN weight는 처음 실행할 때 Hugging Face와 torchvision이 자동으로 받는다.

### 실행 순서

```sh
python detectors.py                    # 세 detector로 validation, test box 생성
python evaluate_depth.py --sizes small # Depth Anything 평가 (base, large도 각각)
python train_distance.py geometry mobilenet resnet18 resnet50 --epochs 30
python summarize_results.py            # 표와 오차, 검출률 그림
python plot_safety.py                  # 안전성 시뮬레이션 그림
pytest                                 # 단위 테스트
```

시뮬레이터 검증은 KITTI 단계가 끝난 뒤(KITTI로 학습한 checkpoint와 detector 결과가 있어야 한다) 아래 순서로 실행한다. macOS에서 확인했다.

```sh
python sim_dataset.py --rebuild              # 시나리오 주행과 라벨 저장 (수 시간)
python train_distance.py resnet18 --sim --epochs 30
python sim_demo.py                           # figures/demo.mp4 생성 (ffmpeg 필요)
```

| 파일 | 내용 |
| --- | --- |
| [kitti.py](kitti.py) | KITTI 라벨 읽기, 대상 필터 |
| [splits.py](splits.py) | drive 단위 train, validation, test 분할 |
| [object_dataset.py](object_dataset.py) | crop과 box 정보 생성, cache |
| [distance_model.py](distance_model.py) | DistanceNet 정의 |
| [train_distance.py](train_distance.py) | 학습과 test 평가 |
| [depth_baseline.py](depth_baseline.py), [evaluate_depth.py](evaluate_depth.py) | Depth Anything 평가 |
| [detectors.py](detectors.py), [matching.py](matching.py) | detector 실행, threshold 선택, 정답 box와의 matching |
| [safety_sim.py](safety_sim.py), [impact_speed.py](impact_speed.py) | 충돌 시뮬레이션 |
| [plot_safety.py](plot_safety.py), [summarize_results.py](summarize_results.py) | 결과 표와 그림 |
| [sim.py](sim.py) | MetaDrive 카메라 설정, 자동 라벨, 보행자 배치 |
| [sim_dataset.py](sim_dataset.py) | 시뮬레이터 주행 데이터 생성과 시나리오 단위 분할 |
| [sim_demo.py](sim_demo.py), [demo_hud.py](demo_hud.py) | 스스로 제동하는 상황 실행과 영상 생성 |
