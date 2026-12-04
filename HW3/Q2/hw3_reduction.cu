// Completed from the DD2360 Assignment 3 reduction template.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned int kThreads = 256;
constexpr unsigned int kWarpSize = 32;
constexpr unsigned int kWarpsPerBlock = kThreads / kWarpSize;
using Clock = std::chrono::steady_clock;

void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

__device__ float thread_sum(const float* input, std::size_t size) {
    const auto stride = std::size_t{blockDim.x} * gridDim.x;
    float sum = 0.0f;
    for (auto i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < size; i += stride) {
        sum += input[i];
    }
    return sum;
}

__global__ void reduction_kernel(const float* input, std::size_t size, float* output) {
    __shared__ float partial[kThreads];
    const unsigned int tid = threadIdx.x;
    partial[tid] = thread_sum(input, size);
    __syncthreads();

    for (unsigned int offset = kThreads / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            partial[tid] += partial[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(output, partial[0]);
    }
}

__device__ float warp_sum(float sum) {
    for (unsigned int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

__global__ void reduction_warp_kernel(const float* input, std::size_t size, float* output) {
    __shared__ float warp_totals[kWarpsPerBlock];
    const unsigned int lane = threadIdx.x % kWarpSize;
    const unsigned int warp = threadIdx.x / kWarpSize;
    const float sum = warp_sum(thread_sum(input, size));
    if (lane == 0) {
        warp_totals[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float total = warp_sum(lane < kWarpsPerBlock ? warp_totals[lane] : 0.0f);
        if (lane == 0) {
            atomicAdd(output, total);
        }
    }
}

void launch_reduction(bool use_warp, const float* input, std::size_t size, float* output,
                      int blocks) {
    check(cudaMemsetAsync(output, 0, sizeof(float)), "clear output");
    if (use_warp) {
        reduction_warp_kernel<<<blocks, kThreads>>>(input, size, output);
    } else {
        reduction_kernel<<<blocks, kThreads>>>(input, size, output);
    }
    check(cudaGetLastError(), "launch reduction");
}

double median(std::vector<double>& timings) {
    std::sort(timings.begin(), timings.end());
    const auto size = timings.size();
    return (timings[(size - 1) / 2] + timings[size / 2]) / 2;
}

std::size_t parse_unsigned(const std::string& value, std::size_t max) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected an unsigned integer: " + value);
    }
    const auto number = std::stoull(value);
    if (number > max) {
        throw std::out_of_range("value is too large: " + value);
    }
    return static_cast<std::size_t>(number);
}

void validate(float sum, double reference) {
    const double absolute_error = std::abs(static_cast<double>(sum) - reference);
    const double tolerance = std::max(1e-6, std::abs(reference) * 1e-5);
    if (!std::isfinite(sum) || absolute_error > tolerance) {
        throw std::runtime_error("CPU/GPU mismatch: CPU=" + std::to_string(reference) +
                                 ", GPU=" + std::to_string(sum));
    }
}

void run(std::size_t size, bool use_warp, int repeats) {
    std::vector<float> input(size);
    std::mt19937 rng(2360);
    for (float& value : input) {
        // The high 24 bits produce exact multiples of 2^-24 in [0, 1).
        value = static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f);
    }

    const double reference = std::accumulate(input.begin(), input.end(), 0.0);
    volatile double cpu_sum = reference;
    std::vector<double> cpu_times(repeats);
    for (double& elapsed : cpu_times) {
        const auto start = Clock::now();
        // Force a fresh pass over the unchanged input for each measurement.
        std::atomic_signal_fence(std::memory_order_seq_cst);
        cpu_sum = std::accumulate(input.begin(), input.end(), 0.0);
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    if (cpu_sum != reference) {
        throw std::runtime_error("CPU reference changed during timing");
    }

    int device_id = 0;
    cudaDeviceProp device{};
    check(cudaGetDevice(&device_id), "get active GPU");
    check(cudaGetDeviceProperties(&device, device_id), "read GPU properties");
    const auto needed = (size + kThreads - 1) / kThreads;
    const auto cap = std::size_t{8} * static_cast<unsigned int>(device.multiProcessorCount);
    const int blocks = static_cast<int>(std::max(std::size_t{1}, std::min(needed, cap)));

    float* d_input = nullptr;
    float* d_output = nullptr;
    const auto input_bytes = size * sizeof(float);
    check(cudaMalloc(&d_input, std::max(input_bytes, sizeof(float))), "allocate input");
    check(cudaMalloc(&d_output, sizeof(float)), "allocate output");
    if (input_bytes != 0) {
        check(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice),
              "upload input");
    }

    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "create start event");
    check(cudaEventCreate(&stop), "create stop event");
    launch_reduction(use_warp, d_input, size, d_output, blocks);
    check(cudaDeviceSynchronize(), "complete warm-up");

    std::vector<double> gpu_device_times(repeats);
    float device_sum = 0.0f;
    for (double& elapsed : gpu_device_times) {
        check(cudaEventRecord(start), "start device timing");
        launch_reduction(use_warp, d_input, size, d_output, blocks);
        check(cudaEventRecord(stop), "stop device timing");
        check(cudaEventSynchronize(stop), "wait for device timing");
        float milliseconds = 0.0f;
        check(cudaEventElapsedTime(&milliseconds, start, stop), "read device timing");
        elapsed = static_cast<double>(milliseconds) * 1000;
        check(cudaMemcpy(&device_sum, d_output, sizeof(float), cudaMemcpyDeviceToHost),
              "download device result");
        validate(device_sum, reference);
    }

    std::vector<double> gpu_transfer_times(repeats);
    for (double& elapsed : gpu_transfer_times) {
        const auto transfer_start = Clock::now();
        if (input_bytes != 0) {
            check(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice),
                  "upload input");
        }
        launch_reduction(use_warp, d_input, size, d_output, blocks);
        float transfer_sum = 0.0f;
        check(cudaMemcpy(&transfer_sum, d_output, sizeof(float), cudaMemcpyDeviceToHost),
              "download transfer-inclusive result");
        elapsed = std::chrono::duration<double, std::micro>(Clock::now() - transfer_start).count();
        validate(transfer_sum, reference);
    }

    check(cudaEventDestroy(stop), "destroy stop event");
    check(cudaEventDestroy(start), "destroy start event");
    check(cudaFree(d_output), "free output");
    check(cudaFree(d_input), "free input");

    const double absolute_error = std::abs(static_cast<double>(device_sum) - reference);
    std::cout << size << ',' << (use_warp ? "warp" : "shared") << ',' << blocks << ','
              << kThreads << ',' << device.multiProcessorCount << ',' << repeats << ','
              << std::fixed << std::setprecision(6) << median(cpu_times) << ','
              << median(gpu_device_times) << ',' << median(gpu_transfer_times) << ','
              << std::setprecision(9) << reference << ',' << device_sum << ','
              << absolute_error << ",PASS\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--header") {
        std::cout << "n,variant,grid,block,sms,repeats,cpu_us,gpu_device_us,gpu_transfer_us,"
                     "cpu_sum,gpu_sum,abs_error,validation\n";
        return 0;
    }
    if (argc < 2 || argc > 4) {
        std::cerr << "Usage: " << argv[0] << " N [shared|warp] [repeats]\n";
        return 1;
    }
    try {
        const auto size = parse_unsigned(argv[1], std::numeric_limits<std::size_t>::max() /
                                                    sizeof(float));
        const std::string variant = argc >= 3 ? argv[2] : "warp";
        const auto repeats = argc == 4 ? parse_unsigned(argv[3], std::numeric_limits<int>::max())
                                       : 30;
        if ((variant != "shared" && variant != "warp") || repeats == 0) {
            throw std::invalid_argument("expected shared or warp, and repeats > 0");
        }
        run(size, variant == "warp", static_cast<int>(repeats));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
