// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <tuple>

#include "sif/filters.hpp"
#include "sif/metrics.hpp"

using namespace sif;

namespace {

// Odd sizes on purpose: they exercise vector tails, borders and tiny images.
const std::vector<std::pair<int, int>> kSizes = {{1, 1}, {2, 3}, {7, 5}, {9, 9}, {16, 8},
                                                 {17, 13}, {64, 31}, {101, 77}, {256, 129}};

std::vector<Backend> optimized_backends() {
    std::vector<Backend> v;
    for (Backend b : {Backend::AVX2, Backend::AVX2_OMP, Backend::CUDA})
        if (backend_available(b)) v.push_back(b);
    return v;
}

double max_abs_diff(const Image& a, const Image& b) { return compare(a, b).max_abs; }

}  // namespace

// --------------------------------------------------------------------------------- kernel / metrics

TEST(GaussianKernel, NormalisedAndSymmetric) {
    for (float sigma : {0.3f, 1.0f, 2.5f, 7.0f}) {
        auto k = gaussian_kernel(sigma);
        EXPECT_EQ(static_cast<int>(k.size()), 2 * gaussian_radius(sigma) + 1);
        EXPECT_NEAR(std::accumulate(k.begin(), k.end(), 0.0), 1.0, 1e-12);
        for (std::size_t i = 0; i < k.size() / 2; ++i) EXPECT_DOUBLE_EQ(k[i], k[k.size() - 1 - i]);
        for (std::size_t i = 0; i < k.size() / 2; ++i) EXPECT_LT(k[i], k[i + 1]);
    }
}

TEST(GaussianKernel, RejectsNonPositiveSigma) {
    EXPECT_THROW(gaussian_kernel(0.0f), std::invalid_argument);
    EXPECT_THROW(gaussian_kernel(-1.0f), std::invalid_argument);
}

TEST(Metrics, IdenticalImagesGiveInfinitePsnr) {
    Image a = make_noise_image(13, 7);
    auto s = compare(a, a);
    EXPECT_EQ(s.max_abs, 0.0);
    EXPECT_TRUE(std::isinf(s.psnr_db));
}

TEST(Metrics, KnownError) {
    Image ref(4, 1), test(4, 1);
    ref.px = {0.f, 1.f, 0.f, 1.f};  // peak = 1
    test.px = {0.1f, 1.f, 0.f, 1.f};
    auto s = compare(test, ref);
    EXPECT_NEAR(s.max_abs, 0.1, 1e-6);
    EXPECT_NEAR(s.mse, 0.01 / 4, 1e-8);
    EXPECT_NEAR(s.psnr_db, 10 * std::log10(1.0 / (0.01 / 4)), 1e-4);
}

// --------------------------------------------------------------------------------- analytic properties

class AllBackends : public ::testing::TestWithParam<Backend> {
protected:
    void SetUp() override {
        if (!backend_available(GetParam())) GTEST_SKIP() << backend_name(GetParam()) << " not available";
    }
};

TEST_P(AllBackends, GaussianOfConstantIsConstant) {
    Image img(37, 21, 0.625f);
    Image out = gaussian_blur(img, 1.7f, GetParam());
    for (float v : out.px) EXPECT_NEAR(v, 0.625f, 1e-6f);
}

TEST_P(AllBackends, GaussianPreservesMeanAwayFromBorders) {
    // An impulse far from the border should spread out but keep (almost) unit mass.
    Image img(64, 64, 0.0f);
    img.at(32, 32) = 1.0f;
    Image out = gaussian_blur(img, 2.0f, GetParam());
    double sum = std::accumulate(out.px.begin(), out.px.end(), 0.0);
    EXPECT_NEAR(sum, 1.0, 1e-5);
    EXPECT_GT(out.at(32, 32), out.at(33, 32));
    EXPECT_FLOAT_EQ(out.at(31, 32), out.at(33, 32));  // symmetry
}

TEST_P(AllBackends, SobelOfConstantIsZero) {
    Image img(29, 11, 0.3f);
    Image out = sobel(img, GetParam());
    for (float v : out.px) EXPECT_EQ(v, 0.0f);
}

TEST_P(AllBackends, SobelVerticalStepEdge) {
    // Left half 0, right half 1: |gx| = 4 on the two columns adjacent to the edge, 0 elsewhere.
    const int w = 40, h = 12;
    Image img(w, h, 0.0f);
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x) img.at(x, y) = 1.0f;
    Image out = sobel(img, GetParam());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float expected = (x == w / 2 - 1 || x == w / 2) ? 4.0f : 0.0f;
            EXPECT_FLOAT_EQ(out.at(x, y), expected) << "x=" << x << " y=" << y;
        }
}

TEST_P(AllBackends, SobelDiagonalRampMagnitude) {
    // f(x, y) = 0.01*(x + y): gx = gy = 8 * 0.01 in the interior, so |g| = 0.08 * sqrt(2).
    Image img(50, 30);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) img.at(x, y) = 0.01f * (x + y);
    Image out = sobel(img, GetParam());
    for (int y = 1; y < img.height - 1; ++y)
        for (int x = 1; x < img.width - 1; ++x) EXPECT_NEAR(out.at(x, y), 0.08f * std::sqrt(2.0f), 1e-5f);
}

TEST_P(AllBackends, ResizeSameSizeIsIdentity) {
    Image img = make_noise_image(45, 23, 7);
    Image out = resize_bilinear(img, 45, 23, GetParam());
    EXPECT_EQ(max_abs_diff(out, img), 0.0);
}

TEST_P(AllBackends, ResizeOfLinearRampIsExactInInterior) {
    // Bilinear interpolation reproduces affine functions exactly (up to rounding).
    Image img(32, 20);
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) img.at(x, y) = 0.02f * x + 0.03f * y;
    Image out = resize_bilinear(img, 77, 51, GetParam());
    const double sx = 32.0 / 77, sy = 20.0 / 51;
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            const double fx = (x + 0.5) * sx - 0.5, fy = (y + 0.5) * sy - 0.5;
            if (fx < 0 || fy < 0 || fx > 31 || fy > 19) continue;  // clamped border region
            EXPECT_NEAR(out.at(x, y), 0.02 * fx + 0.03 * fy, 2e-6) << x << "," << y;
        }
}

TEST_P(AllBackends, ResizeDownscaleByTwoAveragesPairs) {
    // Exact 2x downscale with pixel-centre alignment samples exactly between source pixels.
    Image img = make_noise_image(16, 10, 3);
    Image out = resize_bilinear(img, 8, 5, GetParam());
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 8; ++x) {
            const float e = 0.25f * (img.at(2 * x, 2 * y) + img.at(2 * x + 1, 2 * y) + img.at(2 * x, 2 * y + 1) +
                                     img.at(2 * x + 1, 2 * y + 1));
            EXPECT_NEAR(out.at(x, y), e, 1e-6f);
        }
}

TEST_P(AllBackends, ResizeRejectsBadSize) {
    Image img(4, 4, 0.f);
    EXPECT_ANY_THROW(resize_bilinear(img, 0, 4, GetParam()));
}

INSTANTIATE_TEST_SUITE_P(Backends, AllBackends,
                         ::testing::Values(Backend::Scalar, Backend::AVX2, Backend::AVX2_OMP, Backend::CUDA),
                         [](const auto& info) {
                             switch (info.param) {
                                 case Backend::Scalar: return std::string("Scalar");
                                 case Backend::AVX2: return std::string("AVX2");
                                 case Backend::AVX2_OMP: return std::string("AVX2_OMP");
                                 default: return std::string("CUDA");
                             }
                         });

// --------------------------------------------------------------------------------- cross-backend agreement

TEST(CrossBackend, GaussianMatchesScalar) {
    for (auto [w, h] : kSizes)
        for (float sigma : {0.5f, 1.5f, 4.0f}) {
            Image img = make_test_image(w, h);
            Image ref = scalar::gaussian_blur(img, sigma);
            for (Backend b : optimized_backends())
                EXPECT_LT(max_abs_diff(gaussian_blur(img, sigma, b), ref), 1e-6)
                    << backend_name(b) << " " << w << "x" << h << " sigma=" << sigma;
        }
}

TEST(CrossBackend, SobelMatchesScalar) {
    for (auto [w, h] : kSizes) {
        Image img = make_test_image(w, h);
        Image ref = scalar::sobel(img);
        for (Backend b : optimized_backends())
            EXPECT_LT(max_abs_diff(sobel(img, b), ref), 2e-6) << backend_name(b) << " " << w << "x" << h;
    }
}

TEST(CrossBackend, ResizeMatchesScalar) {
    for (auto [w, h] : kSizes)
        for (auto [ow, oh] : std::vector<std::pair<int, int>>{{1, 1}, {w * 2, h * 2}, {(w + 1) / 2, (h + 2) / 3}, {37, 19}}) {
            Image img = make_test_image(w, h);
            Image ref = scalar::resize_bilinear(img, ow, oh);
            for (Backend b : optimized_backends())
                EXPECT_LT(max_abs_diff(resize_bilinear(img, ow, oh, b), ref), 1e-6)
                    << backend_name(b) << " " << w << "x" << h << " -> " << ow << "x" << oh;
        }
}

TEST(CrossBackend, AvxSingleAndMultiThreadedAreBitIdentical) {
    if (!backend_available(Backend::AVX2_OMP)) GTEST_SKIP();
    Image img = make_test_image(513, 257);
    EXPECT_EQ(max_abs_diff(gaussian_blur(img, 2.f, Backend::AVX2), gaussian_blur(img, 2.f, Backend::AVX2_OMP)), 0.0);
    EXPECT_EQ(max_abs_diff(sobel(img, Backend::AVX2), sobel(img, Backend::AVX2_OMP)), 0.0);
    EXPECT_EQ(max_abs_diff(resize_bilinear(img, 700, 300, Backend::AVX2),
                           resize_bilinear(img, 700, 300, Backend::AVX2_OMP)), 0.0);
}

TEST(CrossBackend, FloatScalarCloseToDoubleReference) {
    Image img = make_test_image(200, 150);
    ImageD imgd = convert<double>(img);
    EXPECT_LT(compare(scalar::gaussian_blur(img, 2.f), scalar::gaussian_blur(imgd, 2.f)).max_abs, 1e-6);
    EXPECT_LT(compare(scalar::sobel(img), scalar::sobel(imgd)).max_abs, 2e-6);
    EXPECT_LT(compare(scalar::resize_bilinear(img, 333, 99), scalar::resize_bilinear(imgd, 333, 99)).max_abs, 1e-6);
}

TEST(Cuda, ExplicitFmaKernelsAreBitIdenticalToAvx2) {
    if (!backend_available(Backend::CUDA) || !backend_available(Backend::AVX2)) GTEST_SKIP();
    // Same weights, same summation order, same single-rounding FMAs => same bits.
    Image img = make_test_image(301, 203);
    EXPECT_EQ(max_abs_diff(cuda::gaussian_blur(img, 2.f), avx2::gaussian_blur(img, 2.f, false)), 0.0);
    EXPECT_EQ(max_abs_diff(cuda::sobel(img), avx2::sobel(img, false)), 0.0);
    EXPECT_EQ(max_abs_diff(cuda::resize_bilinear(img, 555, 111), avx2::resize_bilinear(img, 555, 111, false)), 0.0);
}

TEST(Cuda, TextureResizeIsApproximate) {
    if (!backend_available(Backend::CUDA)) GTEST_SKIP() << "CUDA not available";
    Image img = make_test_image(128, 96);
    Image ref = scalar::resize_bilinear(img, 300, 200);
    auto s = compare(cuda::resize_bilinear_texture(img, 300, 200), ref);
    // Hardware filtering uses 8-bit fractional weights: error is bounded but far above FP32 rounding.
    EXPECT_LT(s.max_abs, 1.0 / 128);
    EXPECT_GT(s.psnr_db, 50.0);
}
