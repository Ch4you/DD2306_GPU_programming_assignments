// HW4 Q2 starter (copy of HW1 matrix_mul.cu). Search for TODO. Not compiled.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
__global__ void matrixMultiply(const T* a, const T* b, T* c, int tileRows, int tileCols, int n, int p) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    // Out of bounds check
    if (row >= tileRows || col >= tileCols) return;

    T sum = 0;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[size_t(k) * p + col];
    }
    c[row * p + col] = sum;
}

template<class T>
T input(size_t index, uint32_t seed) {
    uint32_t x = static_cast<uint32_t>(index) + seed;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return T(int((x ^ (x >> 16)) & 7u) - 4) / T(16);
}

double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    const auto mid = times.size() / 2;
    return times.size() % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2;
}

// this function is used to validate the GPU result against a CPU reference implementation. 
// It computes C = A * B on the CPU and compares it to the GPU result.
template<class T>
bool validate(const T* a, const T* b, const T* c, int n, int p, size_t checks, size_t cCount) {
    for (size_t sample = 0; sample < checks; ++sample) {
        // Include the first/last entries and spread the other checks across C.
        const size_t i = sample * (cCount - 1) / std::max<size_t>(1, checks - 1);
        const size_t row = i / p;
        const size_t col = i % p;
        double expected = 0;
        for (int k = 0; k < n; ++k) {
            expected += double(a[row * n + k]) * double(b[size_t(k) * p + col]);
        }
        if (double(c[i]) != expected) {
            std::cerr << "FAIL at (" << row << ',' << col << "): CPU=" << expected
                      << ", GPU=" << c[i] << '\n';
            return false;
        }
    }
    return true;
}

template<class T>
int run(int m, int n, int p, int repetitions, int tileWidth,int tileHeight, int streamCount,
        const std::string& precision) {
    const dim3 block(16, 16);
    const dim3 grid(1 + (p - 1) / block.x, 1 + (m - 1) / block.y);
    // TODO 1: host memory -> cudaMallocHost (pinned)
    // std::vector<T> a(size_t(m) * n), b(size_t(n) * p), c(size_t(m) * p);
    size_t aCount = size_t(m) * n;
    size_t bCount = size_t(n) * p;
    size_t cCount = size_t(m) * p;
    T *a = nullptr, *b = nullptr, *c = nullptr;

    // Allocate pinned host memory for A, B, and C
    checkCuda(cudaMallocHost(&a, aCount*sizeof(T)));
    checkCuda(cudaMallocHost(&b, bCount*sizeof(T)));
    checkCuda(cudaMallocHost(&c, cCount*sizeof(T)));
    // Fill A and B with random values
    for (size_t i = 0; i < aCount; ++i) a[i] = input<T>(i, 113);
    for (size_t i = 0; i < bCount; ++i) b[i] = input<T>(i, 271);

    // Create streamCount streams (the count is only known at run time, so use a vector)
    std::vector<cudaStream_t> streams(streamCount);
    for (int i = 0; i < streamCount; ++i) {
        checkCuda(cudaStreamCreate(&streams[i]));
    }
    // Allocate device memory for A, B, and C
    T *da = nullptr, *db = nullptr, *dc = nullptr;
    const size_t aBytes = aCount * sizeof(T);
    const size_t bBytes = bCount * sizeof(T);
    const size_t cBytes = cCount * sizeof(T);
    checkCuda(cudaMalloc(&da, aBytes));
    checkCuda(cudaMalloc(&db, bBytes));
    checkCuda(cudaMalloc(&dc, cBytes));
    
    // Set up the timing loop. 
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    std::vector<double> end2end;
    end2end.reserve(repetitions);

    // Run the matrix multiplication multiple times to get timing statistics
    for (int rep = repetitions > 1 ? -1 : 0; rep < repetitions; ++rep) {
        const auto start = Clock::now();
        // tile version: 
        const int numTilesX = (p + tileWidth - 1) / tileWidth;
        const int numTilesY = (m + tileHeight - 1) / tileHeight;

        for(int tile_x=0;tile_x<numTilesX;++tile_x){
            for (int tile_y = 0; tile_y < numTilesY; ++tile_y) {
                const int rowStart = tile_y * tileHeight;
                const int rowEnd = std::min(rowStart + tileHeight, m);
                const int colStart = tile_x * tileWidth;
                const int colEnd = std::min(colStart + tileWidth, p);
                const size_t tileRows = rowEnd - rowStart;
                const size_t tileCols = colEnd - colStart;
                cudaStream_t st = streams[(tile_x*numTilesY+tile_y) % streamCount];
                T* tileA = da + size_t(rowStart) * n;
                T* tileB = db + size_t(colStart);
                T* tileC = dc + size_t(rowStart) * p + size_t(colStart);
                
                // For each tile, copy the corresponding segment of A and B to device asynchronously on stream s % streamCount
                checkCuda(cudaMemcpyAsync(tileA, a + size_t(rowStart) * n, tileRows * n * sizeof(T), cudaMemcpyHostToDevice, st));
                checkCuda(cudaMemcpy2DAsync(tileB, p * sizeof(T), b + size_t(colStart), p * sizeof(T), tileCols * sizeof(T), n, cudaMemcpyHostToDevice, st));
                // Launch the kernal on stream s % streamCount
                dim3 tileGrid((tileCols+block.x-1)/block.x, (tileRows+block.y-1)/block.y);
                matrixMultiply<<<tileGrid, block, 0, st>>>(tileA, tileB, tileC, tileRows, tileCols, n, p);
                checkCuda(cudaGetLastError());
                // Copy the result segment back to host asynchronously on stream s % streamCount
                checkCuda(cudaMemcpy2DAsync(c + size_t(rowStart) * p + size_t(colStart), p * sizeof(T), tileC, p * sizeof(T), tileCols * sizeof(T), tileRows, cudaMemcpyDeviceToHost, st));
            }
        }

        // Wait for all streams to finish
        for(int s=0;s<streamCount;++s){
            checkCuda(cudaStreamSynchronize(streams[s]));
        }
        const auto done = Clock::now();

        if (rep >= 0) {
            end2end.push_back(Ms(done - start).count());
        }
    }
    // destroy streams, free device memory
    for (int i = 0; i < streamCount; ++i) {
        checkCuda(cudaStreamDestroy(streams[i]));
    }
    checkCuda(cudaFree(da));
    checkCuda(cudaFree(db));
    checkCuda(cudaFree(dc));

    const size_t checks = cCount <= 10000000 / size_t(n)
        ? cCount : std::min<size_t>(cCount, 257);
    if (!validate(a, b, c, n, p, checks, cCount)) return EXIT_FAILURE;
    std::cerr << "PASS " << precision << ": " << checks << '/' << cCount
              << " CPU checks, grid=" << grid.x << 'x' << grid.y
              << ", block=" << block.x << 'x' << block.y << '\n';
    std::cout << precision << ',' << m << ',' << n << ',' << p << ','
              << std::fixed << std::setprecision(6)
              << median(end2end) << '\n';

    // Free pinned host memory
    checkCuda(cudaFreeHost(a));
    checkCuda(cudaFreeHost(b));
    checkCuda(cudaFreeHost(c));
    return EXIT_SUCCESS;
}

int positive(const char* arg) {
    size_t parsed = 0;
    const int value = std::stoi(arg, &parsed);
    if (value < 1 || arg[parsed] != '\0') throw std::invalid_argument("positive integer required");
    return value;
}

int main(int argc, char** argv) {
    try {
        if (argc < 5 || argc > 9) throw std::invalid_argument("wrong argument count");
        const std::string precision = argv[1];
        const int m = positive(argv[2]), n = positive(argv[3]), p = positive(argv[4]);
        const int repetitions = argc >= 6 ? positive(argv[5]) : 1;
        const int tileWidth = argc >= 7 ? positive(argv[6]) : 64;
        const int tileHeight = argc >= 8 ? positive(argv[7]) : 64;
        const int streamCount = argc >= 9 ? positive(argv[8]) : 4;
        if (precision == "double") return run<double>(m, n, p, repetitions, tileWidth, tileHeight, streamCount, precision);
        if (precision == "float") return run<float>(m, n, p, repetitions, tileWidth, tileHeight, streamCount, precision);
        throw std::invalid_argument("precision must be double or float");
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\nUsage: hw4_tiles double|float M N P [repetitions [tileWidth [tileHeight [streams]]]]\n";
        return EXIT_FAILURE;
    }
}
