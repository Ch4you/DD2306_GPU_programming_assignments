// Completed from the DD2360 Assignment 3 histogram template.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Counter = std::uint32_t;
constexpr unsigned int NUM_BINS = 4096;
constexpr Counter kLimit = 127;
constexpr int kThreads = 256;
constexpr int kSaturationBlocks = NUM_BINS / kThreads;
constexpr std::size_t kBinBytes = NUM_BINS * sizeof(Counter);

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

__global__ void histogram_global(const Counter* input, std::uint64_t size, Counter* bins) {
    const auto stride = std::uint64_t{blockDim.x} * gridDim.x;
    for (auto i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
         i < size; i += stride) {
        atomicAdd(&bins[input[i]], 1u);
    }
}

__global__ void histogram_kernel(unsigned int* input, unsigned int* bins,
                                 unsigned int num_elements, unsigned int num_bins) {
    __shared__ Counter local[NUM_BINS];
    for (unsigned bin = threadIdx.x; bin < num_bins; bin += blockDim.x) {
        local[bin] = 0;
    }
    __syncthreads();

    const auto stride = std::uint64_t{blockDim.x} * gridDim.x;
    for (auto i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
         i < num_elements; i += stride) {
        atomicAdd(&local[input[i]], 1u);
    }
    __syncthreads();

    for (unsigned bin = threadIdx.x; bin < num_bins; bin += blockDim.x) {
        const Counter count = local[bin];
        if (count != 0) {
            atomicAdd(&bins[bin], count);
        }
    }
}

__global__ void convert_kernel(unsigned int* bins, unsigned int num_bins) {
    const unsigned bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin < num_bins) {
        bins[bin] = min(bins[bin], kLimit);
    }
}

void run_histogram(bool shared, Counter* input, Counter size,
                   Counter* bins, int blocks) {
    check(cudaMemsetAsync(bins, 0, kBinBytes), "clear bins");
    if (shared) {
        histogram_kernel<<<blocks, kThreads>>>(input, bins, size, NUM_BINS);
    } else {
        histogram_global<<<blocks, kThreads>>>(input, size, bins);
    }
    check(cudaGetLastError(), "launch histogram");
    convert_kernel<<<kSaturationBlocks, kThreads>>>(bins, NUM_BINS);
    check(cudaGetLastError(), "launch saturation");
}

std::uint64_t parse_unsigned(const std::string& value, std::uint64_t max) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer: " + value);
    }
    const auto number = std::stoull(value);
    if (number > max) {
        throw std::out_of_range("value is too large: " + value);
    }
    return number;
}

void run(Counter size, const std::string& distribution, bool shared,
         int repeats, const char* csv_path) {
    std::vector<Counter> input(size);
    std::vector<Counter> expected(NUM_BINS, 0);
    std::mt19937 rng(2360);
    for (Counter& value : input) {
        value = distribution == "uniform" ? (rng() & (NUM_BINS - 1)) : 0;
        if (expected[value] < kLimit) {
            ++expected[value];
        }
    }

    cudaDeviceProp device{};
    int device_id = 0;
    check(cudaGetDevice(&device_id), "get active GPU");
    check(cudaGetDeviceProperties(&device, device_id), "read GPU properties");
    const auto blocks_needed = (std::uint64_t{size} + kThreads - 1) / kThreads;
    const auto blocks_max = std::uint64_t{8} * device.multiProcessorCount;
    const int blocks = static_cast<int>(
        std::max(std::uint64_t{1}, std::min(blocks_needed, blocks_max)));

    Counter* d_input = nullptr;
    Counter* d_bins = nullptr;
    const auto input_bytes = input.size() * sizeof(Counter);
    check(cudaMalloc(&d_input, std::max(input_bytes, sizeof(Counter))), "allocate input");
    check(cudaMalloc(&d_bins, kBinBytes), "allocate bins");
    if (!input.empty()) {
        check(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice),
              "upload input");
    }

    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    run_histogram(shared, d_input, size, d_bins, blocks);
    check(cudaDeviceSynchronize(), "complete warm-up");

    std::vector<float> timings(repeats);
    for (float& elapsed : timings) {
        check(cudaEventRecord(start), "start timing");
        run_histogram(shared, d_input, size, d_bins, blocks);
        check(cudaEventRecord(stop), "stop timing");
        check(cudaEventSynchronize(stop), "wait for timing");
        check(cudaEventElapsedTime(&elapsed, start, stop), "read elapsed time");
    }
    std::sort(timings.begin(), timings.end());
    const float median = (timings[(repeats - 1) / 2] + timings[repeats / 2]) / 2;

    std::vector<Counter> actual(NUM_BINS);
    check(cudaMemcpy(actual.data(), d_bins, kBinBytes, cudaMemcpyDeviceToHost), "download bins");
    check(cudaEventDestroy(stop), "destroy stop event");
    check(cudaEventDestroy(start), "destroy start event");
    check(cudaFree(d_bins), "free bins");
    check(cudaFree(d_input), "free input");
    const auto mismatch = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (mismatch.first != expected.end()) {
        throw std::runtime_error("CPU/GPU mismatch at bin " +
                                 std::to_string(mismatch.first - expected.begin()));
    }

    if (csv_path != nullptr) {
        std::ofstream csv(csv_path);
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv << "bin,count\n";
        for (unsigned int bin = 0; bin < NUM_BINS; ++bin) {
            csv << bin << ',' << actual[bin] << '\n';
        }
        csv.close();
    }
    std::cout << "GPU=" << device.name << " SMs=" << device.multiProcessorCount
              << "\nN=" << size << " distribution=" << distribution
              << " variant=" << (shared ? "shared" : "global")
              << " histogram_grid=" << blocks << " histogram_block=" << kThreads
              << " saturation_grid=" << kSaturationBlocks << " saturation_block=" << kThreads
              << "\nmedian_ms=" << std::fixed << std::setprecision(6) << median
              << " repeats=" << repeats << " validation=PASS\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "Usage: " << argv[0]
                  << " N uniform|single-bin global|shared [repeats] [output.csv]\n";
        return 1;
    }
    try {
        const auto size = static_cast<Counter>(
            parse_unsigned(argv[1], std::numeric_limits<Counter>::max()));
        const std::string distribution = argv[2];
        const std::string variant = argv[3];
        const int repeats = argc >= 5
            ? static_cast<int>(parse_unsigned(argv[4], std::numeric_limits<int>::max())) : 30;
        if ((distribution != "uniform" && distribution != "single-bin") ||
            (variant != "global" && variant != "shared") || repeats == 0) {
            throw std::invalid_argument("expected a listed distribution and variant, and repeats > 0");
        }
        run(size, distribution, variant == "shared", repeats, argc == 6 ? argv[5] : nullptr);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
