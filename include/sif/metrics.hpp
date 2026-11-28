// SPDX-License-Identifier: MIT
#pragma once

#include "sif/image.hpp"

namespace sif {

struct ErrorStats {
    double max_abs = 0.0;  ///< max |test - ref|
    double mean_abs = 0.0; ///< mean |test - ref|
    double mse = 0.0;      ///< mean squared error
    double psnr_db = 0.0;  ///< 10*log10(peak^2 / mse); +inf when the images are identical
    double peak = 0.0;     ///< dynamic range of the reference image (max - min) used for PSNR
};

/// Compare `test` against `ref` (accumulated in double). Images must have identical dimensions.
template <typename A, typename B>
ErrorStats compare(const ImageT<A>& test, const ImageT<B>& ref);

}  // namespace sif
