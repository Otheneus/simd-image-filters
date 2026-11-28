// SPDX-License-Identifier: MIT
// Internal helpers shared by all backends. Sharing these guarantees that every backend uses
// bit-identical filter weights and sampling coordinates, so measured differences come only from
// the arithmetic (FMA contraction, summation order, hardware interpolation, ...).
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "sif/image.hpp"

namespace sif::detail {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/// Per-axis sampling table for bilinear resize (pixel-centre alignment).
template <typename T>
struct ResizeAxis {
    std::vector<int> i0, i1;
    std::vector<T> frac;
};

template <typename T>
ResizeAxis<T> make_resize_axis(int in_size, int out_size) {
    ResizeAxis<T> a;
    a.i0.resize(out_size);
    a.i1.resize(out_size);
    a.frac.resize(out_size);
    const double scale = static_cast<double>(in_size) / out_size;
    for (int o = 0; o < out_size; ++o) {
        double s = (o + 0.5) * scale - 0.5;
        s = std::clamp(s, 0.0, static_cast<double>(in_size - 1));
        const int i = static_cast<int>(std::floor(s));
        a.i0[o] = i;
        a.i1[o] = std::min(i + 1, in_size - 1);
        a.frac[o] = static_cast<T>(s - i);
    }
    return a;
}

/// (Re)allocate only when the dimensions change, so repeated calls reuse memory.
template <typename T>
void ensure_size(ImageT<T>& img, int w, int h) {
    if (img.width != w || img.height != h || img.px.size() != static_cast<std::size_t>(w) * h) img = ImageT<T>(w, h);
}

/// Per-thread scratch image (e.g. the intermediate of a separable filter), reused across calls.
template <typename T>
ImageT<T>& workspace(int w, int h) {
    thread_local ImageT<T> ws;
    ensure_size(ws, w, h);
    return ws;
}

template <typename T>
std::vector<T> cast_vec(const std::vector<double>& v) {
    return std::vector<T>(v.begin(), v.end());
}

}  // namespace sif::detail
