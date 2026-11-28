// SPDX-License-Identifier: MIT
// Benchmarks every backend at several image sizes and measures each backend's error against the
// plain C++ float version (and against a double-precision reference).
//
//   sif_bench [--sizes 256,512,1024] [--min-time 0.5] [--csv out.csv] [--md out.md] [--acc-size 2048]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "sif/filters.hpp"
#include "sif/metrics.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace sif;
using Clock = std::chrono::steady_clock;

namespace {

struct Variant {
    std::string name;
    std::function<void(const Image&, Image&, cuda::Timing*)> run;
    bool gpu = false;
};

struct Row {
    std::string filter, variant;
    int size = 0;
    double ms = 0, kernel_ms = -1, speedup = 1;
    ErrorStats vs_plain, vs_double;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// Runs `fn` repeatedly (after one warm-up) until `min_time` seconds have elapsed (3..200 runs).
template <typename F>
std::vector<double> time_runs(F&& fn, double min_time) {
    fn();
    std::vector<double> t;
    const auto start = Clock::now();
    while (t.size() < 3 || (t.size() < 200 && std::chrono::duration<double>(Clock::now() - start).count() < min_time)) {
        const auto t0 = Clock::now();
        fn();
        t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    return t;
}

std::string cpu_name() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
    return "unknown CPU";
}

std::string fmt(double v, int prec = 3) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(prec) << v;
    return s.str();
}

std::string fmt_err(double v) {
    if (v == 0) return "0";
    std::ostringstream s;
    s << std::scientific << std::setprecision(2) << v;
    return s.str();
}

std::string fmt_psnr(double v) { return std::isinf(v) ? "∞ (identical)" : fmt(v, 1); }

std::vector<int> parse_sizes(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(std::stoi(tok));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes = {256, 512, 1024, 2048, 4096};
    double min_time = 0.5;
    int acc_size = 2048;
    std::string csv_path = "results.csv", md_path = "results.md";
    const float sigma = 2.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--sizes") sizes = parse_sizes(next());
        else if (a == "--min-time") min_time = std::stod(next());
        else if (a == "--csv") csv_path = next();
        else if (a == "--md") md_path = next();
        else if (a == "--acc-size") acc_size = std::stoi(next());
        else { std::cerr << "usage: sif_bench [--sizes a,b,c] [--min-time s] [--csv f] [--md f] [--acc-size n]\n"; return 2; }
    }
    if (std::find(sizes.begin(), sizes.end(), acc_size) == sizes.end()) acc_size = sizes.back();

    const bool have_avx = backend_available(Backend::AVX2);
    const bool have_omp = backend_available(Backend::AVX2_OMP);
    const bool have_cuda = backend_available(Backend::CUDA);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    struct Filter {
        std::string name;
        std::function<ImageD(const ImageD&)> ref_double;
        std::vector<Variant> variants;  // variants[0] is the plain C++ baseline
    };

    auto resize_dims = [](const Image& s) { return std::pair<int, int>{s.width * 3 / 2, s.height * 3 / 2}; };

    std::vector<Filter> filters;
    {
        Filter f{"Gaussian blur (σ=2, 13 taps)", [=](const ImageD& s) { return scalar::gaussian_blur(s, sigma); }, {}};
        f.variants.push_back({"plain C++", [=](const Image& s, Image& o, cuda::Timing*) { scalar::gaussian_blur(s, o, sigma); }});
        if (have_avx) f.variants.push_back({"AVX2", [=](const Image& s, Image& o, cuda::Timing*) { avx2::gaussian_blur(s, o, sigma, false); }});
        if (have_omp) f.variants.push_back({"AVX2+OpenMP", [=](const Image& s, Image& o, cuda::Timing*) { avx2::gaussian_blur(s, o, sigma, true); }});
        if (have_cuda) f.variants.push_back({"CUDA", [=](const Image& s, Image& o, cuda::Timing* t) { o = cuda::gaussian_blur(s, sigma, t); }, true});
        filters.push_back(f);
    }
    {
        Filter f{"Sobel magnitude", [](const ImageD& s) { return scalar::sobel(s); }, {}};
        f.variants.push_back({"plain C++", [](const Image& s, Image& o, cuda::Timing*) { scalar::sobel(s, o); }});
        if (have_avx) f.variants.push_back({"AVX2", [](const Image& s, Image& o, cuda::Timing*) { avx2::sobel(s, o, false); }});
        if (have_omp) f.variants.push_back({"AVX2+OpenMP", [](const Image& s, Image& o, cuda::Timing*) { avx2::sobel(s, o, true); }});
        if (have_cuda) f.variants.push_back({"CUDA", [](const Image& s, Image& o, cuda::Timing* t) { o = cuda::sobel(s, t); }, true});
        filters.push_back(f);
    }
    {
        // A non-dyadic scale (fractions are multiples of 1/3) so hardware texture filtering shows its error.
        Filter f{"Bilinear resize (1.5× upscale)", [](const ImageD& s) { return scalar::resize_bilinear(s, s.width * 3 / 2, s.height * 3 / 2); }, {}};
        f.variants.push_back({"plain C++", [=](const Image& s, Image& o, cuda::Timing*) { auto [w, h] = resize_dims(s); scalar::resize_bilinear(s, o, w, h); }});
        if (have_avx) f.variants.push_back({"AVX2", [=](const Image& s, Image& o, cuda::Timing*) { auto [w, h] = resize_dims(s); avx2::resize_bilinear(s, o, w, h, false); }});
        if (have_omp) f.variants.push_back({"AVX2+OpenMP", [=](const Image& s, Image& o, cuda::Timing*) { auto [w, h] = resize_dims(s); avx2::resize_bilinear(s, o, w, h, true); }});
        if (have_cuda) {
            f.variants.push_back({"CUDA", [=](const Image& s, Image& o, cuda::Timing* t) { auto [w, h] = resize_dims(s); o = cuda::resize_bilinear(s, w, h, t); }, true});
            f.variants.push_back({"CUDA (texture unit)", [=](const Image& s, Image& o, cuda::Timing* t) { auto [w, h] = resize_dims(s); o = cuda::resize_bilinear_texture(s, w, h, t); }, true});
        }
        filters.push_back(f);
    }

    std::cerr << "CPU: " << cpu_name() << ", OpenMP threads: " << threads << "\n";
    if (have_cuda) std::cerr << "GPU: " << cuda::device_name() << "\n";

    std::vector<Row> rows;
    for (const auto& f : filters) {
        for (int n : sizes) {
            const Image img = make_test_image(n, n);
            const ImageD ref_d = f.ref_double(convert<double>(img));
            Image ref_plain;
            double plain_ms = 0;
            for (std::size_t vi = 0; vi < f.variants.size(); ++vi) {
                const auto& v = f.variants[vi];
                Image out;  // reused across repetitions, so CPU timings exclude allocation
                std::vector<double> kernel_times, gpu_total_times;
                auto times = time_runs([&] {
                    cuda::Timing t;
                    v.run(img, out, &t);
                    if (v.gpu) {
                        kernel_times.push_back(t.kernel_ms);
                        gpu_total_times.push_back(t.total_ms());
                    }
                }, min_time);
                if (v.gpu) {  // drop the warm-up sample recorded by time_runs' first call
                    kernel_times.erase(kernel_times.begin());
                    gpu_total_times.erase(gpu_total_times.begin());
                }
                Row r;
                r.filter = f.name;
                r.variant = v.name;
                r.size = n;
                // GPU: CUDA-event time of upload + kernels + download (excludes cudaMalloc/cudaFree).
                r.ms = v.gpu ? median(gpu_total_times) : median(times);
                if (v.gpu) r.kernel_ms = median(kernel_times);
                if (vi == 0) { ref_plain = out; plain_ms = r.ms; }
                r.speedup = plain_ms / r.ms;
                r.vs_plain = compare(out, ref_plain);
                r.vs_double = compare(out, ref_d);
                rows.push_back(r);
                std::cerr << std::left << std::setw(30) << f.name << std::setw(6) << n << std::setw(22) << v.name
                          << std::right << std::setw(10) << fmt(r.ms) << " ms  x" << std::setw(7) << fmt(r.speedup, 1)
                          << "  maxerr " << fmt_err(r.vs_plain.max_abs) << "\n";
            }
        }
    }

    // ------------------------------------------------------------------ CSV
    {
        std::ofstream csv(csv_path);
        csv << "filter,size,variant,median_ms,kernel_ms,speedup_vs_plain,max_abs_vs_plain,mean_abs_vs_plain,psnr_vs_plain_db,"
               "max_abs_vs_double,psnr_vs_double_db\n";
        for (const auto& r : rows)
            csv << '"' << r.filter << "\"," << r.size << ',' << r.variant << ',' << r.ms << ','
                << (r.kernel_ms >= 0 ? std::to_string(r.kernel_ms) : "") << ',' << r.speedup << ',' << r.vs_plain.max_abs
                << ',' << r.vs_plain.mean_abs << ',' << r.vs_plain.psnr_db << ',' << r.vs_double.max_abs << ','
                << r.vs_double.psnr_db << '\n';
    }

    // ------------------------------------------------------------------ Markdown
    std::ofstream md(md_path);
    md << "<!-- generated by sif_bench -->\n";
    md << "**CPU:** " << cpu_name() << " — " << threads << " OpenMP threads";
    if (have_cuda) md << "  \n**GPU:** " << cuda::device_name();
    md << "  \nTimes are medians over repeated runs (≥ " << min_time << " s per cell, one warm-up run); output buffers are reused between runs. "
       << "Speed-up is relative to plain C++.";
    if (have_cuda) md << " CUDA times are CUDA-event measurements of host→device copy + kernels + device→host copy "
                          "(pageable host memory, device allocation excluded); kernel-only time is in [brackets].";
    md << "\n\n";

    for (const auto& f : filters) {
        md << "#### " << f.name << " — time in ms (speed-up)\n\n| Size |";
        for (const auto& v : f.variants) md << ' ' << v.name << " |";
        md << "\n|---:|";
        for (std::size_t i = 0; i < f.variants.size(); ++i) md << "---:|";
        md << '\n';
        for (int n : sizes) {
            md << "| " << n << "×" << n << " |";
            for (const auto& v : f.variants)
                for (const auto& r : rows)
                    if (r.filter == f.name && r.variant == v.name && r.size == n) {
                        md << ' ' << fmt(r.ms) << " (" << fmt(r.speedup, 1) << "×)";
                        if (r.kernel_ms >= 0) md << " [" << fmt(r.kernel_ms) << "]";
                        md << " |";
                    }
            md << '\n';
        }
        md << '\n';
    }

    md << "#### Accuracy at " << acc_size << "×" << acc_size << "\n\n"
       << "Error of each version against the plain C++ float result, and against a double-precision "
          "plain C++ reference. PSNR uses the reference image's dynamic range as peak.\n\n"
       << "| Filter | Version | max abs err vs plain | mean abs err vs plain | PSNR vs plain (dB) | max abs err vs double | PSNR vs double (dB) |\n"
       << "|---|---|---:|---:|---:|---:|---:|\n";
    for (const auto& r : rows)
        if (r.size == acc_size)
            md << "| " << r.filter << " | " << r.variant << " | " << fmt_err(r.vs_plain.max_abs) << " | "
               << fmt_err(r.vs_plain.mean_abs) << " | " << fmt_psnr(r.vs_plain.psnr_db) << " | "
               << fmt_err(r.vs_double.max_abs) << " | " << fmt_psnr(r.vs_double.psnr_db) << " |\n";
    md << '\n';
    std::cerr << "wrote " << csv_path << " and " << md_path << "\n";
    return 0;
}
