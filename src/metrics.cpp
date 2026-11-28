// SPDX-License-Identifier: MIT
#include "sif/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace sif {

template <typename A, typename B>
ErrorStats compare(const ImageT<A>& test, const ImageT<B>& ref) {
    if (test.width != ref.width || test.height != ref.height)
        throw std::invalid_argument("compare: image dimensions differ");
    ErrorStats s;
    if (ref.size() == 0) return s;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    double sum_abs = 0.0, sum_sq = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref.px[i]);
        const double d = static_cast<double>(test.px[i]) - r;
        lo = std::min(lo, r);
        hi = std::max(hi, r);
        sum_abs += std::abs(d);
        sum_sq += d * d;
        s.max_abs = std::max(s.max_abs, std::abs(d));
    }
    const double n = static_cast<double>(ref.size());
    s.mean_abs = sum_abs / n;
    s.mse = sum_sq / n;
    s.peak = hi - lo > 0 ? hi - lo : 1.0;
    s.psnr_db = s.mse == 0.0 ? std::numeric_limits<double>::infinity()
                             : 10.0 * std::log10(s.peak * s.peak / s.mse);
    return s;
}

template ErrorStats compare(const ImageT<float>&, const ImageT<float>&);
template ErrorStats compare(const ImageT<float>&, const ImageT<double>&);
template ErrorStats compare(const ImageT<double>&, const ImageT<double>&);
template ErrorStats compare(const ImageT<double>&, const ImageT<float>&);

}  // namespace sif
