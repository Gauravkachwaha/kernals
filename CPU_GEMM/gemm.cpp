#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

constexpr int kTileSize = 32;
constexpr int kMaximumThreads = 8;
using GemmFunction = void (*)(const std::vector<float>&,
                              const std::vector<float>&,
                              std::vector<float>&, int, int);

void naive_gemm(const std::vector<float>& a, const std::vector<float>& b,
                std::vector<float>& c, int n, int thread_count) {
    (void)thread_count;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            for (int k = 0; k < n; ++k) {
                c[row * n + col] += a[row * n + k] * b[k * n + col];
            }
        }
    }
}

void tiled_rows(const std::vector<float>& a, const std::vector<float>& b,
                std::vector<float>& c, int n, int first_row, int last_row) {
    for (int row_block = first_row; row_block < last_row;
         row_block += kTileSize) {
        const int row_end = std::min(row_block + kTileSize, last_row);
        for (int col_block = 0; col_block < n; col_block += kTileSize) {
            const int col_end = std::min(col_block + kTileSize, n);
            for (int k_block = 0; k_block < n; k_block += kTileSize) {
                const int k_end = std::min(k_block + kTileSize, n);
                for (int row = row_block; row < row_end; ++row) {
                    for (int k = k_block; k < k_end; ++k) {
                        const float a_value = a[row * n + k];
                        for (int col = col_block; col < col_end; ++col) {
                            c[row * n + col] += a_value * b[k * n + col];
                        }
                    }
                }
            }
        }
    }
}

void tiled_gemm(const std::vector<float>& a, const std::vector<float>& b,
                std::vector<float>& c, int n, int thread_count) {
    (void)thread_count;
    tiled_rows(a, b, c, n, 0, n);
}

void threaded_tiled_gemm(const std::vector<float>& a,
                         const std::vector<float>& b, std::vector<float>& c,
                         int n, int thread_count) {
    thread_count = std::max(1, std::min(thread_count, kMaximumThreads));
    thread_count = std::min(thread_count, n);
    std::array<std::thread, kMaximumThreads> workers;
    const int rows_per_thread = (n + thread_count - 1) / thread_count;

    for (int worker = 0; worker < thread_count; ++worker) {
        const int first_row = worker * rows_per_thread;
        const int last_row = std::min(first_row + rows_per_thread, n);
        workers[worker] = std::thread([&, first_row, last_row]() {
            tiled_rows(a, b, c, n, first_row, last_row);
        });
    }
    for (int worker = 0; worker < thread_count; ++worker) {
        workers[worker].join();
    }
}

double measure_milliseconds(GemmFunction gemm,
                            const std::vector<float>& a,
                            const std::vector<float>& b,
                            std::vector<float>& c, int n, int thread_count) {
    std::vector<double> samples;
    for (int repeat = 0; repeat < 3; ++repeat) {
        std::fill(c.begin(), c.end(), 0.0f);
        const auto start = std::chrono::steady_clock::now();
        gemm(a, b, c, n, thread_count);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

float maximum_error(const std::vector<float>& reference,
                    const std::vector<float>& result) {
    float max_error = 0.0f;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        max_error = std::max(max_error, std::fabs(reference[i] - result[i]));
    }
    return max_error;
}

bool verify_size(int n) {
    std::vector<float> a(n * n), b(n * n), reference(n * n), result(n * n);
    std::mt19937 generator(42 + n);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    for (float& value : a) value = values(generator);
    for (float& value : b) value = values(generator);

    naive_gemm(a, b, reference, n, 1);
    std::fill(result.begin(), result.end(), 0.0f);
    tiled_gemm(a, b, result, n, 1);
    if (maximum_error(reference, result) > 1e-4f) return false;

    const std::array<int, 4> thread_counts = {1, 2, 4, 8};
    for (int count : thread_counts) {
        std::fill(result.begin(), result.end(), 0.0f);
        threaded_tiled_gemm(a, b, result, n, count);
        if (maximum_error(reference, result) > 1e-4f) return false;
    }
    return true;
}

int main() {
    const std::array<int, 3> sizes = {256, 512, 1024};
    const std::array<int, 4> thread_counts = {1, 2, 4, 8};
    std::cout << "N,Implementation,Threads,Milliseconds,Speedup,GFLOPS\n";

    if (!verify_size(259)) {
        std::cerr << "Correctness check failed for non-tile-aligned size 259\n";
        return 1;
    }
    for (int n : sizes) {
        if (!verify_size(n)) {
            std::cerr << "Correctness check failed for size " << n << '\n';
            return 1;
        }

        std::vector<float> a(n * n), b(n * n), c(n * n);
        std::mt19937 generator(100 + n);
        std::uniform_real_distribution<float> values(-1.0f, 1.0f);
        for (float& value : a) value = values(generator);
        for (float& value : b) value = values(generator);

        const double naive_ms =
            measure_milliseconds(naive_gemm, a, b, c, n, 1);
        const double operations = 2.0 * n * n * n;
        std::cout << n << ",naive,1," << naive_ms << ",1.00,"
                  << operations / (naive_ms * 1e6) << '\n';

        const double tiled_ms =
            measure_milliseconds(tiled_gemm, a, b, c, n, 1);
        std::cout << n << ",tiled,1," << tiled_ms << ','
                  << naive_ms / tiled_ms << ','
                  << operations / (tiled_ms * 1e6) << '\n';

        for (int count : thread_counts) {
            const double threaded_ms = measure_milliseconds(
                threaded_tiled_gemm, a, b, c, n, count);
            std::cout << n << ",threaded_tiled," << count << ','
                      << threaded_ms << ',' << naive_ms / threaded_ms << ','
                      << operations / (threaded_ms * 1e6) << '\n';
        }
    }
}
