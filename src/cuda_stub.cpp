// SPDX-License-Identifier: MIT
// Used when the library is built without CUDA: the backend reports itself unavailable.
#include <stdexcept>

#include "sif/filters.hpp"

namespace sif::cuda {

bool available() { return false; }
std::string device_name() { return {}; }

static Image unavailable() { throw std::runtime_error("sif was built without CUDA support"); }

Image gaussian_blur(const Image&, float, Timing*) { return unavailable(); }
Image sobel(const Image&, Timing*) { return unavailable(); }
Image resize_bilinear(const Image&, int, int, Timing*) { return unavailable(); }
Image resize_bilinear_texture(const Image&, int, int, Timing*) { return unavailable(); }

}  // namespace sif::cuda
