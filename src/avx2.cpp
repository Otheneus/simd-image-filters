// SPDX-License-Identifier: MIT
// AVX2 + FMA implementations. With `threaded == true` rows are distributed across OpenMP threads.
// Edge pixels / ragged tails use std::fma so every output pixel follows the same rounding as the
// vector lanes (one rounding per multiply-add).
#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common.hpp"
#include "sif/filters.hpp"

namespace sif::avx2 {

using detail::clampi;

void gaussian_blur(const Image& src, Image& dst, float sigma, bool threaded) {
    const int w = src.width, h = src.height;
    const std::vector<float> k = detail::cast_vec<float>(gaussian_kernel(sigma));
    const int r = static_cast<int>(k.size() / 2);
    const int taps = 2 * r + 1;
    Image& tmp = detail::workspace<float>(w, h);
    detail::ensure_size(dst, w, h);
    const float* in = src.data();
    float* t = tmp.data();
    float* out = dst.data();
    (void)threaded;

#pragma omp parallel if (threaded)
    {
        // Horizontal pass: copy each row into a clamp-padded buffer so the inner loop is branch-free.
        std::vector<float> pad(static_cast<std::size_t>(w) + 2 * r + 8, 0.0f);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            const float* row = in + static_cast<std::size_t>(y) * w;
            for (int i = 0; i < r; ++i) pad[i] = row[0];
            std::memcpy(pad.data() + r, row, sizeof(float) * w);
            for (int i = 0; i < r; ++i) pad[r + w + i] = row[w - 1];
            float* o = t + static_cast<std::size_t>(y) * w;
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < taps; ++i)
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(k[i]), _mm256_loadu_ps(pad.data() + x + i), acc);
                _mm256_storeu_ps(o + x, acc);
            }
            for (; x < w; ++x) {
                float acc = 0.0f;
                for (int i = 0; i < taps; ++i) acc = std::fma(k[i], pad[x + i], acc);
                o[x] = acc;
            }
        }
        // (implicit barrier) Vertical pass: accumulate whole rows, 8 columns at a time.
        std::vector<const float*> rows(taps);
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y) {
            for (int i = 0; i < taps; ++i) rows[i] = t + static_cast<std::size_t>(clampi(y + i - r, 0, h - 1)) * w;
            float* o = out + static_cast<std::size_t>(y) * w;
            int x = 0;
            for (; x + 8 <= w; x += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < taps; ++i)
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(k[i]), _mm256_loadu_ps(rows[i] + x), acc);
                _mm256_storeu_ps(o + x, acc);
            }
            for (; x < w; ++x) {
                float acc = 0.0f;
                for (int i = 0; i < taps; ++i) acc = std::fma(k[i], rows[i][x], acc);
                o[x] = acc;
            }
        }
    }
}

namespace {
inline float sobel_px(const float* a, const float* b, const float* c, int x, int w) {
    const int xl = clampi(x - 1, 0, w - 1), xr = clampi(x + 1, 0, w - 1);
    const float gx = (a[xr] + (b[xr] + b[xr]) + c[xr]) - (a[xl] + (b[xl] + b[xl]) + c[xl]);
    const float gy = (c[xl] + (c[x] + c[x]) + c[xr]) - (a[xl] + (a[x] + a[x]) + a[xr]);
    return std::sqrt(std::fma(gx, gx, gy * gy));
}
}  // namespace

void sobel(const Image& src, Image& dst, bool threaded) {
    const int w = src.width, h = src.height;
    detail::ensure_size(dst, w, h);
    const float* in = src.data();
    float* out = dst.data();
    (void)threaded;

#pragma omp parallel for schedule(dynamic, 8) if (threaded)
    for (int y = 0; y < h; ++y) {
        const float* a = in + static_cast<std::size_t>(clampi(y - 1, 0, h - 1)) * w;
        const float* b = in + static_cast<std::size_t>(y) * w;
        const float* c = in + static_cast<std::size_t>(clampi(y + 1, 0, h - 1)) * w;
        float* o = out + static_cast<std::size_t>(y) * w;
        if (w < 10) {
            for (int x = 0; x < w; ++x) o[x] = sobel_px(a, b, c, x, w);
            continue;
        }
        o[0] = sobel_px(a, b, c, 0, w);
        int x = 1;
        // Vector body: needs columns x-1 .. x+8 in range, i.e. x + 8 <= w - 1.
        for (; x + 8 <= w - 1; x += 8) {
            const __m256 al = _mm256_loadu_ps(a + x - 1), am = _mm256_loadu_ps(a + x), ar = _mm256_loadu_ps(a + x + 1);
            const __m256 bl = _mm256_loadu_ps(b + x - 1), br = _mm256_loadu_ps(b + x + 1);
            const __m256 cl = _mm256_loadu_ps(c + x - 1), cm = _mm256_loadu_ps(c + x), cr = _mm256_loadu_ps(c + x + 1);
            const __m256 gx = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(ar, _mm256_add_ps(br, br)), cr),
                                            _mm256_add_ps(_mm256_add_ps(al, _mm256_add_ps(bl, bl)), cl));
            const __m256 gy = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(cl, _mm256_add_ps(cm, cm)), cr),
                                            _mm256_add_ps(_mm256_add_ps(al, _mm256_add_ps(am, am)), ar));
            const __m256 mag = _mm256_sqrt_ps(_mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy)));
            _mm256_storeu_ps(o + x, mag);
        }
        for (; x < w; ++x) o[x] = sobel_px(a, b, c, x, w);
    }
}

void resize_bilinear(const Image& src, Image& dst, int ow, int oh, bool threaded) {
    if (ow <= 0 || oh <= 0) throw std::invalid_argument("resize: output size must be positive");
    const auto ax = detail::make_resize_axis<float>(src.width, ow);
    const auto ay = detail::make_resize_axis<float>(src.height, oh);
    detail::ensure_size(dst, ow, oh);
    const float* in = src.data();
    float* out = dst.data();
    const int iw = src.width;
    (void)threaded;

    // Two-step evaluation per output row, which avoids 4 gathers per 8 pixels:
    //   1. vertical lerp of the two source rows into a contiguous row buffer (plain vector loads),
    //   2. horizontal lerp from that buffer (2 gathers per 8 pixels).
    // This is vertical-then-horizontal, while the scalar reference interpolates horizontally first;
    // the two orders are equal in exact arithmetic but round differently.
#pragma omp parallel if (threaded)
    {
        std::vector<float> vrow(static_cast<std::size_t>(iw));
        float* v = vrow.data();
#pragma omp for schedule(dynamic, 8)
        for (int y = 0; y < oh; ++y) {
            const float* r0 = in + static_cast<std::size_t>(ay.i0[y]) * iw;
            const float* r1 = in + static_cast<std::size_t>(ay.i1[y]) * iw;
            const float fy = ay.frac[y];
            const __m256 vfy = _mm256_set1_ps(fy);
            int x = 0;
            for (; x + 8 <= iw; x += 8) {
                const __m256 a = _mm256_loadu_ps(r0 + x), b = _mm256_loadu_ps(r1 + x);
                _mm256_storeu_ps(v + x, _mm256_fmadd_ps(vfy, _mm256_sub_ps(b, a), a));
            }
            for (; x < iw; ++x) v[x] = std::fma(fy, r1[x] - r0[x], r0[x]);

            float* o = out + static_cast<std::size_t>(y) * ow;
            x = 0;
            for (; x + 8 <= ow; x += 8) {
                const __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ax.i0.data() + x));
                const __m256i i1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ax.i1.data() + x));
                const __m256 fx = _mm256_loadu_ps(ax.frac.data() + x);
                const __m256 a = _mm256_i32gather_ps(v, i0, 4), b = _mm256_i32gather_ps(v, i1, 4);
                _mm256_storeu_ps(o + x, _mm256_fmadd_ps(fx, _mm256_sub_ps(b, a), a));
            }
            for (; x < ow; ++x) {
                const float a = v[ax.i0[x]], b = v[ax.i1[x]];
                o[x] = std::fma(ax.frac[x], b - a, a);
            }
        }
    }
}

Image gaussian_blur(const Image& src, float sigma, bool threaded) { Image d; gaussian_blur(src, d, sigma, threaded); return d; }
Image sobel(const Image& src, bool threaded) { Image d; sobel(src, d, threaded); return d; }
Image resize_bilinear(const Image& src, int ow, int oh, bool threaded) { Image d; resize_bilinear(src, d, ow, oh, threaded); return d; }

}  // namespace sif::avx2
