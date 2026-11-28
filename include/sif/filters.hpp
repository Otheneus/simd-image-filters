// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <vector>

#include "sif/image.hpp"

namespace sif {

/// Implementation strategy.
enum class Backend {
    Scalar,   ///< plain, single-threaded C++ (compiled without auto-vectorisation or FMA contraction)
    AVX2,     ///< hand-written AVX2 + FMA intrinsics, single thread
    AVX2_OMP, ///< AVX2 + FMA intrinsics, rows distributed over OpenMP threads
    CUDA,     ///< NVIDIA GPU (only if built with CUDA and a device is present)
};

const char* backend_name(Backend b);
bool backend_available(Backend b);
std::vector<Backend> available_backends();

// ---------------------------------------------------------------------------------------------
// Dispatching API (float images). All filters use clamp-to-edge border handling.
// ---------------------------------------------------------------------------------------------

/// Separable Gaussian blur, kernel radius = ceil(3 * sigma).
Image gaussian_blur(const Image& src, float sigma, Backend backend = Backend::AVX2_OMP);

/// Sobel gradient magnitude sqrt(gx^2 + gy^2) with the standard 3x3 kernels.
Image sobel(const Image& src, Backend backend = Backend::AVX2_OMP);

/// Bilinear resize using pixel-centre alignment (same convention as OpenCV INTER_LINEAR / PIL).
Image resize_bilinear(const Image& src, int out_width, int out_height, Backend backend = Backend::AVX2_OMP);

// ---------------------------------------------------------------------------------------------
// Backend-specific entry points.
// ---------------------------------------------------------------------------------------------

/// Normalised 1-D Gaussian weights of length 2*radius+1, computed in double precision.
std::vector<double> gaussian_kernel(float sigma);
int gaussian_radius(float sigma);

namespace scalar {
// Templated so a double-precision instantiation can serve as a "ground truth" reference.
template <typename T> ImageT<T> gaussian_blur(const ImageT<T>& src, float sigma);
template <typename T> ImageT<T> sobel(const ImageT<T>& src);
template <typename T> ImageT<T> resize_bilinear(const ImageT<T>& src, int out_width, int out_height);
// Variants writing into `dst`, which is reallocated only if its dimensions differ, so repeated
// calls (e.g. one per video frame) do not allocate.
template <typename T> void gaussian_blur(const ImageT<T>& src, ImageT<T>& dst, float sigma);
template <typename T> void sobel(const ImageT<T>& src, ImageT<T>& dst);
template <typename T> void resize_bilinear(const ImageT<T>& src, ImageT<T>& dst, int out_width, int out_height);
}  // namespace scalar

namespace avx2 {
/// threaded == true distributes rows across OpenMP threads (no-op if built without OpenMP).
Image gaussian_blur(const Image& src, float sigma, bool threaded);
Image sobel(const Image& src, bool threaded);
Image resize_bilinear(const Image& src, int out_width, int out_height, bool threaded);
void gaussian_blur(const Image& src, Image& dst, float sigma, bool threaded);
void sobel(const Image& src, Image& dst, bool threaded);
void resize_bilinear(const Image& src, Image& dst, int out_width, int out_height, bool threaded);
}  // namespace avx2

namespace cuda {
/// Breakdown of one GPU call, in milliseconds (measured with CUDA events, device allocation excluded).
struct Timing {
    float upload_ms = 0.f;
    float kernel_ms = 0.f;
    float download_ms = 0.f;
    float total_ms() const { return upload_ms + kernel_ms + download_ms; }
};

bool available();
std::string device_name();

Image gaussian_blur(const Image& src, float sigma, Timing* timing = nullptr);
Image sobel(const Image& src, Timing* timing = nullptr);
/// Bilinear resize computed with explicit FP32 arithmetic in the kernel.
Image resize_bilinear(const Image& src, int out_width, int out_height, Timing* timing = nullptr);
/// Bilinear resize using the texture unit's hardware filtering (fast, but only 8-bit fractional weights).
Image resize_bilinear_texture(const Image& src, int out_width, int out_height, Timing* timing = nullptr);
}  // namespace cuda

}  // namespace sif
