# Calview

[English](README.md) · 한국어

GPGPU가 쓰는 GPU 메모리를 화면 데이터라 치고 보여 줍니다. 4바이트가 픽셀 하나(XRGB8888)입니다.
oneAPI(SYCL) 코드를 CUDA 백엔드로 실행합니다.

## 필요한 것

- [intel/llvm DPC++ nightly](https://github.com/intel/llvm/releases) (`sycl_linux.tar.gz`, 2026-12-12에서 확인)
- CUDA 툴킷 (13.5에서 확인), SDL3 개발 패키지, NVIDIA GPU

```sh
make DPCPP=/path/to/dpcpp CUDA=/usr/local/cuda
make test
./calview
```

## 조작

| 키 | 동작 |
|---|---|
| 1–9 | 행렬곱, 추론, 정렬, FFT, 반응-확산, N-body, SHA-256, 줄리아, TensorPhys 학습 |
| V | raw(메모리 그대로) / value(숫자로 해석해 색칠) |
| `[` `]` | 화면 폭 1픽셀 조절 (Shift: 절반/2배), `0`은 1024 |
| Space | 일시정지 |
| S | 현재 화면을 PPM으로 저장 |
| Q | 종료 |

창 없이 저장하기: `./calview --workload 5 --frames 300 --dump out.ppm`

학습 영상 만들기 (ffmpeg 필요):

```sh
./calview --workload 9 --record --frames 3752 --every 4 |
  ffmpeg -f rawvideo -pix_fmt bgr0 -s 2048x808 -r 30 -i - -c:v libx264 -crf 22 -pix_fmt yuv420p out.mp4
```

## 라이선스

[Apache License 2.0](LICENSE)
