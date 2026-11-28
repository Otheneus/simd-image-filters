// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sif {

/// Single-channel, row-major, tightly packed image. Pixel values are nominally in [0, 1].
template <typename T>
struct ImageT {
    int width = 0;
    int height = 0;
    std::vector<T> px;

    ImageT() = default;
    ImageT(int w, int h, T fill = T(0)) : width(w), height(h), px(static_cast<std::size_t>(w) * h, fill) {}

    std::size_t size() const { return px.size(); }
    T* data() { return px.data(); }
    const T* data() const { return px.data(); }
    T& at(int x, int y) { return px[static_cast<std::size_t>(y) * width + x]; }
    const T& at(int x, int y) const { return px[static_cast<std::size_t>(y) * width + x]; }
};

using Image = ImageT<float>;
using ImageD = ImageT<double>;

/// Deterministic synthetic test image: gradients, sharp-edged shapes, a sinusoidal pattern and noise.
Image make_test_image(int width, int height, std::uint32_t seed = 12345);

/// Uniform random noise in [0, 1].
Image make_noise_image(int width, int height, std::uint32_t seed = 1);

template <typename To, typename From>
ImageT<To> convert(const ImageT<From>& src) {
    ImageT<To> out(src.width, src.height);
    for (std::size_t i = 0; i < src.size(); ++i) out.px[i] = static_cast<To>(src.px[i]);
    return out;
}

/// Binary PGM (P5, 8-bit) I/O. Values are mapped to/from [0, 1]; out-of-range values are clamped on write.
Image read_pgm(const std::string& path);
void write_pgm(const std::string& path, const Image& img, float scale = 1.0f);

}  // namespace sif
