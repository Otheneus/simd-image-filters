// SPDX-License-Identifier: MIT
#include "sif/image.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace sif {

Image make_test_image(int width, int height, std::uint32_t seed) {
    Image img(width, height);
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.03f);
    const float cx = 0.5f * width, cy = 0.5f * height;
    const float r = 0.3f * std::min(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float u = static_cast<float>(x) / std::max(1, width - 1);
            const float v = static_cast<float>(y) / std::max(1, height - 1);
            float val = 0.25f * u + 0.15f * v;                                       // smooth gradient
            val += 0.15f * std::sin(40.0f * u) * std::cos(25.0f * v);               // texture
            const float dx = x - cx, dy = y - cy;
            if (dx * dx + dy * dy < r * r) val += 0.35f;                            // hard-edged disc
            if (u > 0.1f && u < 0.3f && v > 0.6f && v < 0.9f) val = 0.9f;           // bright rectangle
            if (((x / 16) + (y / 16)) % 2 == 0 && u > 0.7f && v < 0.3f) val = 0.05f; // checkerboard
            val += noise(rng);
            img.at(x, y) = std::clamp(val, 0.0f, 1.0f);
        }
    }
    return img;
}

Image make_noise_image(int width, int height, std::uint32_t seed) {
    Image img(width, height);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(0.0f, 1.0f);
    for (auto& p : img.px) p = d(rng);
    return img;
}

namespace {
void skip_ws_and_comments(std::istream& in) {
    for (;;) {
        int c = in.peek();
        if (c == '#') {
            std::string line;
            std::getline(in, line);
        } else if (std::isspace(c)) {
            in.get();
        } else {
            return;
        }
    }
}
}  // namespace

Image read_pgm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string magic;
    in >> magic;
    if (magic != "P5") throw std::runtime_error(path + ": only binary PGM (P5) is supported");
    int w = 0, h = 0, maxval = 0;
    skip_ws_and_comments(in);
    in >> w;
    skip_ws_and_comments(in);
    in >> h;
    skip_ws_and_comments(in);
    in >> maxval;
    in.get();
    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) throw std::runtime_error(path + ": unsupported PGM header");
    std::vector<unsigned char> buf(static_cast<std::size_t>(w) * h);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!in) throw std::runtime_error(path + ": truncated PGM");
    Image img(w, h);
    for (std::size_t i = 0; i < buf.size(); ++i) img.px[i] = buf[i] / static_cast<float>(maxval);
    return img;
}

void write_pgm(const std::string& path, const Image& img, float scale) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "P5\n" << img.width << ' ' << img.height << "\n255\n";
    std::vector<unsigned char> buf(img.size());
    for (std::size_t i = 0; i < buf.size(); ++i) {
        const float v = std::clamp(img.px[i] * scale, 0.0f, 1.0f);
        buf[i] = static_cast<unsigned char>(std::lround(v * 255.0f));
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

}  // namespace sif
