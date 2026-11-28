# simd-image-filters

A small C++17 image-filter library that implements **Gaussian blur**, **Sobel edge detection** and
**bilinear resize** four ways — plain C++, AVX2, AVX2 + OpenMP, and CUDA — and then measures both
**how fast** each version is and **how far its output drifts** from the plain C++ result.

[![CI](https://github.com/Otheneus/simd-image-filters/actions/workflows/ci.yml/badge.svg)](https://github.com/Otheneus/simd-image-filters/actions/workflows/ci.yml)

| | plain C++ | AVX2 | AVX2 + OpenMP | CUDA |
|---|:---:|:---:|:---:|:---:|
| Gaussian blur (separable, clamp border) | ✔ | ✔ | ✔ | ✔ |
| Sobel gradient magnitude | ✔ | ✔ | ✔ | ✔ |
| Bilinear resize (pixel-centre aligned) | ✔ | ✔ | ✔ | ✔ + hardware-texture variant |

Highlights at 4096×4096 on an i9-13900H (results table below):
Gaussian blur goes from **366 ms → 13.7 ms (26.7×)** with AVX2+OpenMP. Every SIMD/GPU result stays within
**2.4·10⁻⁷** of the plain version (≈ 2 ULP at 1.0, PSNR > 150 dB). The CUDA kernels are
**bit-identical** to the AVX2 code, and the GPU texture unit's built-in interpolation is **~17,000×
less accurate** than doing the arithmetic yourself.

---

## Results

**CPU:** 13th Gen Intel Core i9-13900H (6 P-cores + 8 E-cores, 20 threads), WSL2 Ubuntu 24.04, GCC 13.3 `-O3`  
**GPU:** NVIDIA GeForce RTX 5060 Laptop GPU, CUDA 12.8, `sm_120`

Times are medians over repeated runs (≥ 0.5 s per cell, after one warm-up run); output buffers are
reused between runs. Speed-up is relative to plain C++. **CUDA times are end-to-end** (host→device copy +
kernels + device→host copy, measured with CUDA events on pageable host memory, device allocation not
included); kernel-only time is in **[brackets]**. Test image: synthetic 32-bit float grayscale
(gradients, hard-edged shapes, texture and noise), values in [0, 1].

#### Gaussian blur (σ = 2, 13 taps) — time in ms (speed-up)

| Size | plain C++ | AVX2 | AVX2+OpenMP | CUDA |
|---:|---:|---:|---:|---:|
| 256×256 | 1.395 (1.0×) | 0.133 (10.5×) | 0.030 (46.5×) | 0.319 (4.4×) [0.070] |
| 512×512 | 5.543 (1.0×) | 0.507 (10.9×) | 0.081 (68.3×) | 0.682 (8.1×) [0.091] |
| 1024×1024 | 23.443 (1.0×) | 2.883 (8.1×) | 0.380 (61.6×) | 1.870 (12.5×) [0.160] |
| 2048×2048 | 91.303 (1.0×) | 12.615 (7.2×) | 5.339 (17.1×) | 6.182 (14.8×) [0.408] |
| 4096×4096 | 365.928 (1.0×) | 51.068 (7.2×) | 13.712 (26.7×) | 44.357 (8.2×) [1.731] |

#### Sobel magnitude — time in ms (speed-up)

| Size | plain C++ | AVX2 | AVX2+OpenMP | CUDA |
|---:|---:|---:|---:|---:|
| 256×256 | 0.169 (1.0×) | 0.029 (5.9×) | 0.009 (18.6×) | 0.314 (0.5×) [0.068] |
| 512×512 | 0.667 (1.0×) | 0.112 (5.9×) | 0.021 (31.6×) | 0.754 (0.9×) [0.106] |
| 1024×1024 | 2.817 (1.0×) | 0.467 (6.0×) | 0.074 (38.0×) | 1.849 (1.5×) [0.137] |
| 2048×2048 | 11.565 (1.0×) | 2.502 (4.6×) | 0.852 (13.6×) | 5.903 (2.0×) [0.206] |
| 4096×4096 | 44.011 (1.0×) | 9.765 (4.5×) | 7.065 (6.2×) | 23.010 (1.9×) [0.666] |

#### Bilinear resize (1.5× upscale, N×N → 1.5N×1.5N) — time in ms (speed-up)

| Size | plain C++ | AVX2 | AVX2+OpenMP | CUDA | CUDA (texture unit) |
|---:|---:|---:|---:|---:|---:|
| 256×256 | 0.159 (1.0×) | 0.079 (2.0×) | 0.028 (5.6×) | 0.444 (0.4×) [0.074] | 0.390 (0.4×) [0.069] |
| 512×512 | 0.636 (1.0×) | 0.300 (2.1×) | 0.072 (8.8×) | 0.862 (0.7×) [0.079] | 0.891 (0.7×) [0.079] |
| 1024×1024 | 2.603 (1.0×) | 1.436 (1.8×) | 0.271 (9.6×) | 2.592 (1.0×) [0.124] | 2.588 (1.0×) [0.108] |
| 2048×2048 | 10.759 (1.0×) | 6.877 (1.6×) | 2.559 (4.2×) | 9.413 (1.1×) [0.344] | 10.458 (1.0×) [0.335] |
| 4096×4096 | 45.851 (1.0×) | 29.327 (1.6×) | 11.471 (4.0×) | 39.247 (1.2×) [1.271] | 36.894 (1.2×) [1.194] |

#### Accuracy (2048×2048)

Each version compared against the **plain C++ float** output (the baseline the assignment asks for) and against
a **double-precision** run of the same plain C++ code (a "ground truth" that shows how much error the float
baseline itself has). PSNR = 10·log₁₀(peak² / MSE), with peak = the reference image's dynamic range.

| Filter | Version | max abs err vs plain | mean abs err vs plain | PSNR vs plain (dB) | max abs err vs double | PSNR vs double (dB) |
|---|---|---:|---:|---:|---:|---:|
| Gaussian blur | plain C++ | 0 | 0 | ∞ (identical) | 2.49e-07 | 150.0 |
| Gaussian blur | AVX2 | 2.38e-07 | 1.15e-08 | 151.8 | 2.22e-07 | 150.2 |
| Gaussian blur | AVX2+OpenMP | 2.38e-07 | 1.15e-08 | 151.8 | 2.22e-07 | 150.2 |
| Gaussian blur | CUDA | 2.38e-07 | 1.15e-08 | 151.8 | 2.22e-07 | 150.2 |
| Sobel magnitude | plain C++ | 0 | 0 | ∞ (identical) | 6.52e-07 | 153.6 |
| Sobel magnitude | AVX2 | 2.38e-07 | 9.32e-10 | 177.6 | 6.45e-07 | 153.6 |
| Sobel magnitude | AVX2+OpenMP | 2.38e-07 | 9.32e-10 | 177.6 | 6.45e-07 | 153.6 |
| Sobel magnitude | CUDA | 2.38e-07 | 9.32e-10 | 177.6 | 6.45e-07 | 153.6 |
| Bilinear resize | plain C++ | 0 | 0 | ∞ (identical) | 7.33e-08 | 156.9 |
| Bilinear resize | AVX2 | 1.19e-07 | 8.60e-09 | 154.2 | 6.46e-08 | 156.9 |
| Bilinear resize | AVX2+OpenMP | 1.19e-07 | 8.60e-09 | 154.2 | 6.46e-08 | 156.9 |
| Bilinear resize | CUDA | 1.19e-07 | 8.60e-09 | 154.2 | 6.46e-08 | 156.9 |
| Bilinear resize | **CUDA (texture unit)** | **2.02e-03** | 8.51e-05 | **78.4** | 2.02e-03 | 78.4 |

Error figures for every size, plus raw timings, are in [`results/results.csv`](results/results.csv) and
[`results/results.md`](results/results.md).

### What the numbers say

**Performance**

* **Gaussian blur is compute-bound, so it gains the most.** It does 26 multiply-adds per pixel. Eight-wide FMA
  gives ~7–11× on one core (the theoretical 16× is out of reach because of the per-tap broadcasts and the
  extra row-copy pass). Adding OpenMP gives 46–68× while the working set fits in cache (≤ 1024², i.e. ≤ 12 MB
  for source + scratch + output). At 2048² (48 MB) and above the data spills out of the 24 MB L3 and the run
  becomes DRAM-bandwidth bound, so the multi-threaded speed-up falls to 17–27×.
* **Sobel is memory-bound.** It does only ~20 flops per pixel. AVX2 gives 4.5–6×, and threads give up to 38× in
  cache, but at 4096² it is limited by DRAM: 128 MB (64 MB read + 64 MB written) in 7 ms is ≈ 18 GB/s.
* **Bilinear resize is gather-bound.** The data-dependent horizontal indices need `vgatherdps`, which is slow on
  Raptor Lake (and slower still on the E-cores). Even after restructuring the kernel to do the vertical lerp
  with contiguous loads (2 gathers per 8 pixels instead of 4), single-thread AVX2 reaches only 1.6–2.1×.
  Threads scale it to 4–10×.
* **For the GPU, PCIe is the bottleneck.** The kernels themselves are 8–11× faster than AVX2+OpenMP at 4096²
  (for example 0.67 ms vs 7.1 ms for Sobel, and 36–210× faster than plain C++). But copying a 64 MB image in
  and out of pageable host memory costs 22–43 ms, which wipes out the gain for these single-pass filters. The GPU only pays off when the data
  stays on the device across a pipeline of filters, or with pinned memory and overlapped streams. This
  benchmark deliberately reports the honest end-to-end number.
* **Texture-unit interpolation is not faster here.** Global-memory loads through L1/`__ldg` are just as quick
  on this GPU, and the texture unit costs a great deal of accuracy (below).

**Floating-point accuracy**

* All SIMD/GPU versions match the plain baseline to within **2 ULP** (2.38·10⁻⁷ = 2⁻²², i.e. 2 ULP for values
  in [0.5, 1)). Mean errors are 20–250× smaller still, because most pixels are bit-identical.
* **Where the differences come from.** The plain version is compiled with `-ffp-contract=off` and without
  auto-vectorisation, so every `a*b + c` is rounded twice. The AVX2 and CUDA versions use **fused multiply-add**,
  which rounds once. In the resize filter the AVX2/CUDA code also interpolates vertically first and the
  baseline horizontally first. That order is identical in exact arithmetic but rounds differently. Nothing
  else differs: weights and sample coordinates come from one shared table (`src/common.hpp`).
* **The FMA versions are not less accurate, just different.** Measured against the double-precision
  reference, the FMA versions are as close as or slightly closer than the plain float code (for example
  2.22·10⁻⁷ vs 2.49·10⁻⁷ for the blur). The "error vs plain" column therefore measures *disagreement between
  two equally valid float results*, not a loss of accuracy.
* **CUDA == AVX2, bit for bit.** The kernels use `__fmaf_rn`, `__fadd_rn`, `__fsqrt_rn` and so on in the same
  order as the intrinsics, and a unit test asserts that the outputs are identical. GPU floating point is not
  inherently "fuzzy": the differences people see usually come from compiler contraction, fast-math
  intrinsics or a different summation order.
* **AVX2 vs AVX2+OpenMP is bit-identical too.** Rows are independent, so the thread schedule cannot change the
  result. A parallel *reduction* would be different.
* **Hardware texture filtering is an approximation.** With `cudaFilterModeLinear` the GPU computes the
  interpolation weights in 9-bit fixed point (8 fractional bits). For a 1.5× upscale the fractions are
  multiples of ⅓, which cannot be represented, so the error rises to **2·10⁻³ (≈ ½ of an 8-bit grey level)**
  and PSNR drops from ~155 dB to **78 dB**. That is fine for 8-bit display but not for scientific or
  medical images. With a 2× scale the fractions are ¼ and ¾, which are exact, and the error disappears.
  That is why this benchmark uses 1.5×.

---

## Building

Requirements: CMake ≥ 3.18, a C++17 compiler, a CPU with AVX2 + FMA (Haswell / Zen 1 or newer).
OpenMP and CUDA are optional and detected automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure      # unit tests (GoogleTest is fetched automatically)
./build/sif_bench                               # full benchmark → results.csv / results.md
```

CUDA is built automatically when CMake finds `nvcc` (put it on `PATH` or set `CUDACXX=/path/to/nvcc`).
It targets the GPU in the build machine (`CMAKE_CUDA_ARCHITECTURES=native`). Override that for other
cards, e.g. `-DCMAKE_CUDA_ARCHITECTURES=86`. Blackwell GPUs (RTX 50xx, `sm_120`) need CUDA ≥ 12.8. Use
`-DSIF_ENABLE_CUDA=OFF` to skip CUDA entirely.

Benchmark options: `--sizes 256,512,1024`, `--min-time 0.5` (seconds per cell), `--acc-size 2048`,
`--csv FILE`, `--md FILE`.

Tested with GCC 13 + CUDA 12.8 (WSL2 Ubuntu 24.04); CI also builds and tests with Clang on Ubuntu (no GPU).
The CMake file contains MSVC flags (`/arch:AVX2`), but the MSVC build has not been tested.

## Usage

```cpp
#include <sif/filters.hpp>
#include <sif/metrics.hpp>

sif::Image img = sif::read_pgm("photo.pgm");               // or sif::make_test_image(1920, 1080)

sif::Image blurred = sif::gaussian_blur(img, 2.0f);         // default backend: AVX2 + OpenMP
sif::Image edges   = sif::sobel(img, sif::Backend::CUDA);
sif::Image big     = sif::resize_bilinear(img, 2880, 1620, sif::Backend::AVX2);

// Allocation-free variants for repeated calls (e.g. per video frame):
sif::Image out;
for (auto& frame : frames) sif::avx2::gaussian_blur(frame, out, 2.0f, /*threaded=*/true);

// Accuracy vs. the plain implementation
sif::ErrorStats e = sif::compare(blurred, sif::gaussian_blur(img, 2.0f, sif::Backend::Scalar));
printf("max abs %.3g, PSNR %.1f dB\n", e.max_abs, e.psnr_db);
```

Images are single-channel `float` (`sif::Image`), row-major and tightly packed. `sif::ImageD` (double) is
supported by the scalar backend and is used as the high-precision reference.

## Implementation notes

| | |
|---|---|
| **Borders** | Clamp-to-edge for every filter and backend. |
| **Gaussian** | Radius ⌈3σ⌉ with weights computed in double, normalised, then rounded to float once and shared. Separable: a horizontal pass, then a vertical pass, through a per-thread scratch image. AVX2 horizontal: each row is copied into a clamp-padded buffer so the 8-wide FMA loop has no branches. AVX2 vertical: 8 columns at a time with whole-row vector loads. CUDA: weights in `__constant__` memory, one thread per pixel, two kernels. |
| **Sobel** | Standard 3×3 kernels, magnitude `sqrt(gx² + gy²)`. AVX2 uses 8 unaligned loads per 8 pixels, with the edge columns in scalar code. `_mm256_sqrt_ps` / `__fsqrt_rn` are correctly rounded, so `sqrt` contributes no error. |
| **Resize** | Pixel-centre mapping `src = (dst + 0.5)·scale − 0.5` (the OpenCV `INTER_LINEAR` / PIL convention), clamped to the image. Index and weight tables are precomputed once per axis and shared by every backend. AVX2 does a vertical lerp into a row buffer, then a horizontal lerp with 2 × `vgatherdps`. |
| **Tails** | Ragged ends (width not a multiple of 8) and border pixels use `std::fma`, so every pixel of an AVX2 result follows the same rounding as the vector lanes. |
| **OpenMP** | Rows are split with `schedule(dynamic, 8)`, because static splitting is unbalanced on hybrid P-/E-core CPUs. |
| **Plain C++** | `src/scalar.cpp` is compiled with `-fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off`, so the baseline really is scalar (verified: the object file has no `ymm`/packed/FMA instructions). |

## Tests

`tests/test_filters.cpp` contains 47 GoogleTest cases, run for every available backend:

* **Analytic properties:** a blur of a constant image is constant; an impulse keeps unit mass and stays
  symmetric; Sobel of a constant is 0; a vertical step gives exactly 4 on the two edge columns; a diagonal
  ramp gives `0.08·√2`; a same-size resize is the identity; bilinear interpolation reproduces affine
  functions exactly; an exact 2× downscale averages 2×2 blocks.
* **Cross-backend agreement:** AVX2, AVX2+OpenMP and CUDA agree with plain C++ within 1–2·10⁻⁶ on odd sizes
  from 1×1 to 256×129 (which exercises vector tails and borders), for several σ and resize ratios.
* **Exact equalities:** AVX2 == AVX2+OpenMP bit-for-bit; CUDA == AVX2 bit-for-bit; float plain ≈ double plain.
* **Texture resize:** error bounded below 1/128 and PSNR above 50 dB.
* **Metrics and kernel:** PSNR/MSE on known inputs; Gaussian weights normalised and symmetric; invalid
  arguments are rejected.

Backends that are unavailable at runtime (no AVX2, no GPU) are skipped, not failed.

## Layout

```
include/sif/   image.hpp  filters.hpp  metrics.hpp     public API
src/           scalar.cpp      plain C++ (templated on float/double)
               avx2.cpp        AVX2 + FMA intrinsics, optional OpenMP
               cuda.cu         CUDA kernels (+ cuda_stub.cpp when CUDA is off)
               dispatch.cpp    Backend enum → implementation, CPU feature detection
               common.hpp      shared weight/coordinate tables
               image.cpp metrics.cpp
tests/         GoogleTest unit tests
bench/         sif_bench: timing + error measurement → CSV / Markdown
results/       results from the machine above
```

## License

MIT
