// SPDX-License-Identifier: MIT
// Plain C++ reference implementations. This translation unit is compiled with auto-vectorisation
// and floating-point contraction disabled (see CMakeLists.txt), so it is a genuine scalar baseline
// and every multiply and add is rounded separately (strict IEEE-754 semantics).
#include <cmath>
#include <stdexcept>

#include "common.hpp"
#include "sif/filters.hpp"

namespace sif {

int gaussian_radius(float sigma) {
    if (!(sigma > 0.0f)) throw std::invalid_argument("gaussian sigma must be > 0");
    return std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
}

std::vector<double> gaussian_kernel(float sigma) {
    const int r = gaussian_radius(sigma);
    std::vector<double> k(2 * r + 1);
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) {
        k[i + r] = std::exp(-(static_cast<double>(i) * i) / (2.0 * sigma * sigma));
        sum += k[i + r];
    }
    for (auto& v : k) v /= sum;
    return k;
}

namespace scalar {

using detail::clampi;

template <typename T>
void gaussian_blur(const ImageT<T>& src, ImageT<T>& dst, float sigma) {
    const int w = src.width, h = src.height;
    const std::vector<T> k = detail::cast_vec<T>(gaussian_kernel(sigma));
    const int r = static_cast<int>(k.size() / 2);
    ImageT<T>& tmp = detail::workspace<T>(w, h);
    detail::ensure_size(dst, w, h);

    // Horizontal pass.
    for (int y = 0; y < h; ++y) {
        const T* row = src.data() + static_cast<std::size_t>(y) * w;
        T* out = tmp.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            T acc = 0;
            for (int i = -r; i <= r; ++i) acc += k[i + r] * row[clampi(x + i, 0, w - 1)];
            out[x] = acc;
        }
    }
    // Vertical pass.
    for (int y = 0; y < h; ++y) {
        T* out = dst.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            T acc = 0;
            for (int i = -r; i <= r; ++i)
                acc += k[i + r] * tmp.data()[static_cast<std::size_t>(clampi(y + i, 0, h - 1)) * w + x];
            out[x] = acc;
        }
    }
}

template <typename T>
void sobel(const ImageT<T>& src, ImageT<T>& dst) {
    const int w = src.width, h = src.height;
    detail::ensure_size(dst, w, h);
    for (int y = 0; y < h; ++y) {
        const T* a = src.data() + static_cast<std::size_t>(clampi(y - 1, 0, h - 1)) * w;
        const T* b = src.data() + static_cast<std::size_t>(y) * w;
        const T* c = src.data() + static_cast<std::size_t>(clampi(y + 1, 0, h - 1)) * w;
        for (int x = 0; x < w; ++x) {
            const int xl = clampi(x - 1, 0, w - 1), xr = clampi(x + 1, 0, w - 1);
            const T gx = (a[xr] + (b[xr] + b[xr]) + c[xr]) - (a[xl] + (b[xl] + b[xl]) + c[xl]);
            const T gy = (c[xl] + (c[x] + c[x]) + c[xr]) - (a[xl] + (a[x] + a[x]) + a[xr]);
            dst.data()[static_cast<std::size_t>(y) * w + x] = std::sqrt(gx * gx + gy * gy);
        }
    }
}

template <typename T>
void resize_bilinear(const ImageT<T>& src, ImageT<T>& dst, int ow, int oh) {
    if (ow <= 0 || oh <= 0) throw std::invalid_argument("resize: output size must be positive");
    const auto ax = detail::make_resize_axis<T>(src.width, ow);
    const auto ay = detail::make_resize_axis<T>(src.height, oh);
    detail::ensure_size(dst, ow, oh);
    for (int y = 0; y < oh; ++y) {
        const T* r0 = src.data() + static_cast<std::size_t>(ay.i0[y]) * src.width;
        const T* r1 = src.data() + static_cast<std::size_t>(ay.i1[y]) * src.width;
        const T fy = ay.frac[y];
        T* out = dst.data() + static_cast<std::size_t>(y) * ow;
        for (int x = 0; x < ow; ++x) {
            const int x0 = ax.i0[x], x1 = ax.i1[x];
            const T fx = ax.frac[x];
            const T top = r0[x0] + fx * (r0[x1] - r0[x0]);
            const T bot = r1[x0] + fx * (r1[x1] - r1[x0]);
            out[x] = top + fy * (bot - top);
        }
    }
}

template <typename T>
ImageT<T> gaussian_blur(const ImageT<T>& src, float sigma) { ImageT<T> d; gaussian_blur(src, d, sigma); return d; }
template <typename T>
ImageT<T> sobel(const ImageT<T>& src) { ImageT<T> d; sobel(src, d); return d; }
template <typename T>
ImageT<T> resize_bilinear(const ImageT<T>& src, int ow, int oh) { ImageT<T> d; resize_bilinear(src, d, ow, oh); return d; }

template void gaussian_blur(const ImageT<float>&, ImageT<float>&, float);
template void gaussian_blur(const ImageT<double>&, ImageT<double>&, float);
template void sobel(const ImageT<float>&, ImageT<float>&);
template void sobel(const ImageT<double>&, ImageT<double>&);
template void resize_bilinear(const ImageT<float>&, ImageT<float>&, int, int);
template void resize_bilinear(const ImageT<double>&, ImageT<double>&, int, int);
template ImageT<float> gaussian_blur(const ImageT<float>&, float);
template ImageT<double> gaussian_blur(const ImageT<double>&, float);
template ImageT<float> sobel(const ImageT<float>&);
template ImageT<double> sobel(const ImageT<double>&);
template ImageT<float> resize_bilinear(const ImageT<float>&, int, int);
template ImageT<double> resize_bilinear(const ImageT<double>&, int, int);

}  // namespace scalar
}  // namespace sif
