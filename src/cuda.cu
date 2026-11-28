// SPDX-License-Identifier: MIT
// CUDA backend. Kernels use explicit __fmaf_rn in the same order as the AVX2 code, so on the
// "explicit arithmetic" paths GPU and AVX2 results are expected to be bit-identical.
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "common.hpp"
#include "sif/filters.hpp"

namespace sif::cuda {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define SIF_CUDA(call) check((call), #call)

constexpr int kMaxTaps = 2 * 64 + 1;
__constant__ float c_kernel[kMaxTaps];

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__global__ void gauss_h(const float* __restrict__ in, float* __restrict__ out, int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* row = in + static_cast<size_t>(y) * w;
    float acc = 0.0f;
    for (int i = -r; i <= r; ++i) acc = __fmaf_rn(c_kernel[i + r], __ldg(row + clampi(x + i, 0, w - 1)), acc);
    out[static_cast<size_t>(y) * w + x] = acc;
}

__global__ void gauss_v(const float* __restrict__ in, float* __restrict__ out, int w, int h, int r) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int i = -r; i <= r; ++i)
        acc = __fmaf_rn(c_kernel[i + r], __ldg(in + static_cast<size_t>(clampi(y + i, 0, h - 1)) * w + x), acc);
    out[static_cast<size_t>(y) * w + x] = acc;
}

__global__ void sobel_k(const float* __restrict__ in, float* __restrict__ out, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* a = in + static_cast<size_t>(clampi(y - 1, 0, h - 1)) * w;
    const float* b = in + static_cast<size_t>(y) * w;
    const float* c = in + static_cast<size_t>(clampi(y + 1, 0, h - 1)) * w;
    const int xl = clampi(x - 1, 0, w - 1), xr = clampi(x + 1, 0, w - 1);
    const float al = __ldg(a + xl), am = __ldg(a + x), ar = __ldg(a + xr);
    const float bl = __ldg(b + xl), br = __ldg(b + xr);
    const float cl = __ldg(c + xl), cm = __ldg(c + x), cr = __ldg(c + xr);
    const float gx = __fsub_rn(__fadd_rn(__fadd_rn(ar, __fadd_rn(br, br)), cr), __fadd_rn(__fadd_rn(al, __fadd_rn(bl, bl)), cl));
    const float gy = __fsub_rn(__fadd_rn(__fadd_rn(cl, __fadd_rn(cm, cm)), cr), __fadd_rn(__fadd_rn(al, __fadd_rn(am, am)), ar));
    out[static_cast<size_t>(y) * w + x] = __fsqrt_rn(__fmaf_rn(gx, gx, __fmul_rn(gy, gy)));
}

__global__ void resize_k(const float* __restrict__ in, float* __restrict__ out, int iw, int ow, int oh,
                         const int* __restrict__ xi0, const int* __restrict__ xi1, const float* __restrict__ xf,
                         const int* __restrict__ yi0, const int* __restrict__ yi1, const float* __restrict__ yf) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= ow || y >= oh) return;
    const float* r0 = in + static_cast<size_t>(yi0[y]) * iw;
    const float* r1 = in + static_cast<size_t>(yi1[y]) * iw;
    const int x0 = xi0[x], x1 = xi1[x];
    const float fx = xf[x], fy = yf[y];
    const float a = __ldg(r0 + x0), b = __ldg(r0 + x1), c = __ldg(r1 + x0), d = __ldg(r1 + x1);
    // Vertical first, then horizontal: same operation order as the AVX2 path.
    const float left = __fmaf_rn(fy, __fsub_rn(c, a), a);
    const float right = __fmaf_rn(fy, __fsub_rn(d, b), b);
    out[static_cast<size_t>(y) * ow + x] = __fmaf_rn(fx, __fsub_rn(right, left), left);
}

__global__ void resize_tex_k(cudaTextureObject_t tex, float* __restrict__ out, int ow, int oh,
                             const int* __restrict__ xi0, const float* __restrict__ xf,
                             const int* __restrict__ yi0, const float* __restrict__ yf) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= ow || y >= oh) return;
    // Texel centres sit at integer + 0.5 in unnormalised texture coordinates.
    const float sx = static_cast<float>(xi0[x]) + xf[x] + 0.5f;
    const float sy = static_cast<float>(yi0[y]) + yf[y] + 0.5f;
    out[static_cast<size_t>(y) * ow + x] = tex2D<float>(tex, sx, sy);
}

/// RAII device buffer.
template <typename T>
struct DevBuf {
    T* p = nullptr;
    explicit DevBuf(size_t n) { SIF_CUDA(cudaMalloc(&p, n * sizeof(T) + 1)); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { cudaFree(p); }
};

template <typename T>
void upload(DevBuf<T>& d, const std::vector<T>& h) {
    SIF_CUDA(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

/// Records events at the upload/kernel/download boundaries.
struct EventTimer {
    cudaEvent_t e[4];
    EventTimer() { for (auto& x : e) SIF_CUDA(cudaEventCreate(&x)); }
    ~EventTimer() { for (auto& x : e) cudaEventDestroy(x); }
    void mark(int i) { SIF_CUDA(cudaEventRecord(e[i])); }
    void finish(Timing* t) {
        SIF_CUDA(cudaEventSynchronize(e[3]));
        if (!t) return;
        SIF_CUDA(cudaEventElapsedTime(&t->upload_ms, e[0], e[1]));
        SIF_CUDA(cudaEventElapsedTime(&t->kernel_ms, e[1], e[2]));
        SIF_CUDA(cudaEventElapsedTime(&t->download_ms, e[2], e[3]));
    }
};

dim3 grid_for(int w, int h, dim3 block) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); }

const dim3 kBlock(32, 8);

}  // namespace

bool available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string device_name() {
    if (!available()) return {};
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return {};
    return p.name;
}

Image gaussian_blur(const Image& src, float sigma, Timing* timing) {
    const int w = src.width, h = src.height;
    const std::vector<float> k = detail::cast_vec<float>(gaussian_kernel(sigma));
    if (static_cast<int>(k.size()) > kMaxTaps) throw std::invalid_argument("cuda gaussian: sigma too large");
    const int r = static_cast<int>(k.size() / 2);
    SIF_CUDA(cudaMemcpyToSymbol(c_kernel, k.data(), k.size() * sizeof(float)));
    DevBuf<float> d_in(src.size()), d_tmp(src.size()), d_out(src.size());
    Image dst(w, h);
    EventTimer t;
    t.mark(0);
    upload(d_in, src.px);
    t.mark(1);
    gauss_h<<<grid_for(w, h, kBlock), kBlock>>>(d_in.p, d_tmp.p, w, h, r);
    gauss_v<<<grid_for(w, h, kBlock), kBlock>>>(d_tmp.p, d_out.p, w, h, r);
    SIF_CUDA(cudaGetLastError());
    t.mark(2);
    SIF_CUDA(cudaMemcpy(dst.data(), d_out.p, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    t.mark(3);
    t.finish(timing);
    return dst;
}

Image sobel(const Image& src, Timing* timing) {
    const int w = src.width, h = src.height;
    DevBuf<float> d_in(src.size()), d_out(src.size());
    Image dst(w, h);
    EventTimer t;
    t.mark(0);
    upload(d_in, src.px);
    t.mark(1);
    sobel_k<<<grid_for(w, h, kBlock), kBlock>>>(d_in.p, d_out.p, w, h);
    SIF_CUDA(cudaGetLastError());
    t.mark(2);
    SIF_CUDA(cudaMemcpy(dst.data(), d_out.p, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    t.mark(3);
    t.finish(timing);
    return dst;
}

Image resize_bilinear(const Image& src, int ow, int oh, Timing* timing) {
    if (ow <= 0 || oh <= 0) throw std::invalid_argument("resize: output size must be positive");
    const auto ax = detail::make_resize_axis<float>(src.width, ow);
    const auto ay = detail::make_resize_axis<float>(src.height, oh);
    DevBuf<float> d_in(src.size()), d_out(static_cast<size_t>(ow) * oh);
    DevBuf<int> d_xi0(ow), d_xi1(ow), d_yi0(oh), d_yi1(oh);
    DevBuf<float> d_xf(ow), d_yf(oh);
    upload(d_xi0, ax.i0); upload(d_xi1, ax.i1); upload(d_xf, ax.frac);
    upload(d_yi0, ay.i0); upload(d_yi1, ay.i1); upload(d_yf, ay.frac);
    Image dst(ow, oh);
    EventTimer t;
    t.mark(0);
    upload(d_in, src.px);
    t.mark(1);
    resize_k<<<grid_for(ow, oh, kBlock), kBlock>>>(d_in.p, d_out.p, src.width, ow, oh, d_xi0.p, d_xi1.p, d_xf.p,
                                                  d_yi0.p, d_yi1.p, d_yf.p);
    SIF_CUDA(cudaGetLastError());
    t.mark(2);
    SIF_CUDA(cudaMemcpy(dst.data(), d_out.p, dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
    t.mark(3);
    t.finish(timing);
    return dst;
}

Image resize_bilinear_texture(const Image& src, int ow, int oh, Timing* timing) {
    if (ow <= 0 || oh <= 0) throw std::invalid_argument("resize: output size must be positive");
    const auto ax = detail::make_resize_axis<float>(src.width, ow);
    const auto ay = detail::make_resize_axis<float>(src.height, oh);
    DevBuf<float> d_out(static_cast<size_t>(ow) * oh);
    DevBuf<int> d_xi0(ow), d_yi0(oh);
    DevBuf<float> d_xf(ow), d_yf(oh);
    upload(d_xi0, ax.i0); upload(d_xf, ax.frac);
    upload(d_yi0, ay.i0); upload(d_yf, ay.frac);

    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    cudaArray_t arr = nullptr;
    SIF_CUDA(cudaMallocArray(&arr, &fmt, src.width, src.height));
    cudaResourceDesc res{};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t tex = 0;
    SIF_CUDA(cudaCreateTextureObject(&tex, &res, &td, nullptr));

    Image dst(ow, oh);
    EventTimer t;
    t.mark(0);
    SIF_CUDA(cudaMemcpy2DToArray(arr, 0, 0, src.data(), src.width * sizeof(float), src.width * sizeof(float),
                                 src.height, cudaMemcpyHostToDevice));
    t.mark(1);
    resize_tex_k<<<grid_for(ow, oh, kBlock), kBlock>>>(tex, d_out.p, ow, oh, d_xi0.p, d_xf.p, d_yi0.p, d_yf.p);
    cudaError_t launch = cudaGetLastError();
    t.mark(2);
    if (launch == cudaSuccess)
        launch = cudaMemcpy(dst.data(), d_out.p, dst.size() * sizeof(float), cudaMemcpyDeviceToHost);
    t.mark(3);
    t.finish(timing);
    cudaDestroyTextureObject(tex);
    cudaFreeArray(arr);
    check(launch, "resize_tex_k");
    return dst;
}

}  // namespace sif::cuda
