# collision-avoidance-assist

카메라 한 대로 앞 장애물까지의 거리를 추정해 긴급 제동을 판단하는 프로젝트입니다. 거리 추정 모델의 크기(정확도)와 추론 지연이 차량 속도별 안전에 어떤 영향을 주는지 측정합니다.

## 개발 환경

Nix flake로 Python 3.12, uv, ruff를 고정하고, Python 패키지는 `uv.lock`으로 고정합니다.

```sh
nix develop   # direnv가 있으면 direnv allow
```
