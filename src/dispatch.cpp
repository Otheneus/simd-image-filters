// SPDX-License-Identifier: MIT
#include <stdexcept>

#include "sif/filters.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace sif {

namespace {
bool cpu_has_avx2_fma() {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return true;  // MSVC: assume a Haswell-or-newer CPU
#endif
}
}  // namespace

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Scalar: return "plain C++";
        case Backend::AVX2: return "AVX2";
        case Backend::AVX2_OMP: return "AVX2+OpenMP";
        case Backend::CUDA: return "CUDA";
    }
    return "?";
}

bool backend_available(Backend b) {
    switch (b) {
        case Backend::Scalar: return true;
        case Backend::AVX2: return cpu_has_avx2_fma();
        case Backend::AVX2_OMP:
#ifdef SIF_HAVE_OPENMP
            return cpu_has_avx2_fma();
#else
            return false;
#endif
        case Backend::CUDA: return cuda::available();
    }
    return false;
}

std::vector<Backend> available_backends() {
    std::vector<Backend> v;
    for (Backend b : {Backend::Scalar, Backend::AVX2, Backend::AVX2_OMP, Backend::CUDA})
        if (backend_available(b)) v.push_back(b);
    return v;
}

static void require(Backend b) {
    if (!backend_available(b)) throw std::runtime_error(std::string("backend not available: ") + backend_name(b));
}

Image gaussian_blur(const Image& src, float sigma, Backend b) {
    require(b);
    switch (b) {
        case Backend::Scalar: return scalar::gaussian_blur(src, sigma);
        case Backend::AVX2: return avx2::gaussian_blur(src, sigma, false);
        case Backend::AVX2_OMP: return avx2::gaussian_blur(src, sigma, true);
        case Backend::CUDA: return cuda::gaussian_blur(src, sigma);
    }
    throw std::logic_error("unreachable");
}

Image sobel(const Image& src, Backend b) {
    require(b);
    switch (b) {
        case Backend::Scalar: return scalar::sobel(src);
        case Backend::AVX2: return avx2::sobel(src, false);
        case Backend::AVX2_OMP: return avx2::sobel(src, true);
        case Backend::CUDA: return cuda::sobel(src);
    }
    throw std::logic_error("unreachable");
}

Image resize_bilinear(const Image& src, int ow, int oh, Backend b) {
    require(b);
    switch (b) {
        case Backend::Scalar: return scalar::resize_bilinear(src, ow, oh);
        case Backend::AVX2: return avx2::resize_bilinear(src, ow, oh, false);
        case Backend::AVX2_OMP: return avx2::resize_bilinear(src, ow, oh, true);
        case Backend::CUDA: return cuda::resize_bilinear(src, ow, oh);
    }
    throw std::logic_error("unreachable");
}

}  // namespace sif
