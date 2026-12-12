# Calview

English · [한국어](README.ko-KR.md)

Shows the GPU memory that GPGPU work uses, as if it were screen data. 4 bytes make one pixel (XRGB8888).
oneAPI (SYCL) code running on the CUDA backend.

## Requirements

- [intel/llvm DPC++ nightly](https://github.com/intel/llvm/releases) (`sycl_linux.tar.gz`, checked with 2026-12-12)
- CUDA Toolkit (checked with 13.5), SDL3 development package, an NVIDIA GPU

```sh
make DPCPP=/path/to/dpcpp CUDA=/usr/local/cuda
make test
./calview
```

## Controls

| Key | Action |
|---|---|
| 1–9 | Matrix multiply, inference, sort, FFT, reaction-diffusion, N-body, SHA-256, Julia, TensorPhys training |
| V | raw (memory as is) / value (read as numbers and colored) |
| `[` `]` | Change screen width by 1 pixel (Shift: half/double), `0` resets to 1024 |
| Space | Pause |
| S | Save the current screen as PPM |
| Q | Quit |

Save without a window: `./calview --workload 5 --frames 300 --dump out.ppm`

Record a training video (needs ffmpeg):

```sh
./calview --workload 9 --record --frames 3752 --every 4 |
  ffmpeg -f rawvideo -pix_fmt bgr0 -s 2048x808 -r 30 -i - -c:v libx264 -crf 22 -pix_fmt yuv420p out.mp4
```

## License

[Apache License 2.0](LICENSE)
