// HW3 Bonus: matrix multiplication C(m x p) = A(m x n) * B(n x p) on Tensor Cores (CUDA WMMA).
// gemm() and tiled_gemm() are the FP32 kernels from HW2; wmma_gemm() is new.
//
// The host inputs A and B are double precision. They are converted on the GPU to
//   FP32 for gemm() / tiled_gemm(), and
//   FP16 for wmma_gemm(), which multiplies in FP16 and accumulates in FP32.
// The accuracy reference is a single-threaded FP64 CPU GEMM.
//
// Usage:   ./wmma_gemm m n p [reps] [threadsPerBlock ...]
//   reps             timed launches per kernel after one warm-up (default 10, median reported).
//                    reps = 0 launches every kernel exactly once without timing (use with ncu).
//   threadsPerBlock  block sizes for wmma_gemm(), multiples of 32 up to 1024 (default 256).
// Environment: NOCPU=1 skips the CPU reference (no accuracy figures are then produced).
//
// Machine readable output lines:
//   CSV,m,n,p,kernel,threads,time_ms,max_rel_err,max_elem_rel_err,mean_elem_rel_err
// max_rel_err      = max|C - Cref| / max|Cref|
// max_elem_rel_err = max over entries of |C - Cref| / |Cref|   (mean_elem_rel_err: the mean)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace nvcuda;

#define CUDA_CHECK(stmt)                                                           \
    do {                                                                           \
        cudaError_t err_ = (stmt);                                                 \
        if (err_ != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #stmt, __FILE__,       \
                    __LINE__, cudaGetErrorString(err_));                           \
            exit(EXIT_FAILURE);                                                    \
        }                                                                          \
    } while (0)

constexpr int WARP = 32;
constexpr int TILE = 16;            // WMMA fragment shape: M = N = K = 16
constexpr int CONVERT_THREADS = 256;
constexpr int TILED = 32;           // tile size of tiled_gemm(), the best one in HW2

// ---------------------------------------------------------------------------
// Precision conversion
// ---------------------------------------------------------------------------

__device__ inline void narrow(double v, float& out) { out = static_cast<float>(v); }
__device__ inline void narrow(double v, half& out) { out = __float2half(static_cast<float>(v)); }

// Converts a rows x cols double matrix into a padRows x padCols matrix of type T.
// The padding is filled with zeros, so it does not change the product.
template <typename T>
__global__ void convert_matrix(const double* src, T* dst, int rows, int cols,
                               int padRows, int padCols) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(padRows) * padCols) return;
    const int r = static_cast<int>(idx / padCols);
    const int c = static_cast<int>(idx % padCols);
    const double v = (r < rows && c < cols) ? src[size_t(r) * cols + c] : 0.0;
    narrow(v, dst[idx]);
}

// ---------------------------------------------------------------------------
// FP32 kernels (HW2)
// ---------------------------------------------------------------------------

__global__ void gemm(const float* a, const float* b, float* c, int m, int n, int p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= p) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[size_t(row) * n + k] * b[size_t(k) * p + col];
    }
    c[size_t(row) * p + col] = sum;
}

__global__ void tiled_gemm(const float* a, const float* b, float* c,
                           int m, int n, int p, int tileX, int tileY) {
    extern __shared__ float smem[];
    const int bk = tileX;
    float* as = smem;                 // tileY x bk
    float* bs = smem + tileY * bk;    // bk x tileX

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * tileY + ty;
    const int col = blockIdx.x * tileX + tx;
    const int tid = ty * tileX + tx;
    const int nthreads = tileX * tileY;

    float sum = 0.0f;
    for (int k0 = 0; k0 < n; k0 += bk) {
        for (int idx = tid; idx < tileY * bk; idx += nthreads) {
            const int r = idx / bk, kk = idx % bk;
            const int gr = blockIdx.y * tileY + r, gk = k0 + kk;
            as[idx] = (gr < m && gk < n) ? a[size_t(gr) * n + gk] : 0.0f;
        }
        for (int idx = tid; idx < bk * tileX; idx += nthreads) {
            const int kk = idx / tileX, cc = idx % tileX;
            const int gk = k0 + kk, gc = blockIdx.x * tileX + cc;
            bs[idx] = (gk < n && gc < p) ? b[size_t(gk) * p + gc] : 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < bk; ++kk) {
            sum += as[ty * bk + kk] * bs[kk * tileX + tx];
        }
        __syncthreads();
    }
    if (row < m && col < p) c[size_t(row) * p + col] = sum;
}

// ---------------------------------------------------------------------------
// Tensor Core kernel
// ---------------------------------------------------------------------------

// One warp computes one 16 x 16 tile of C, walking along K in steps of 16.
// A (m x n), B (n x p) and C (m x p) are row-major and every dimension must be a multiple
// of 16 (the conversion routine pads them). blockDim.x must be a multiple of 32; a block
// therefore holds blockDim.x / 32 warps, which take neighbouring tiles of C.
__global__ void wmma_gemm(const half* a, const half* b, float* c, int m, int n, int p) {
    const int tilesM = m / TILE;
    const int tilesN = p / TILE;
    const int tile = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (tile >= tilesM * tilesN) return;          // the whole warp leaves together
    const int tileRow = tile / tilesN;
    const int tileCol = tile % tilesN;

    wmma::fragment<wmma::matrix_a, TILE, TILE, TILE, half, wmma::row_major> aFrag;
    wmma::fragment<wmma::matrix_b, TILE, TILE, TILE, half, wmma::row_major> bFrag;
    wmma::fragment<wmma::accumulator, TILE, TILE, TILE, float> accFrag;
    wmma::fill_fragment(accFrag, 0.0f);

    const half* aRow = a + size_t(tileRow) * TILE * n;
    const half* bCol = b + size_t(tileCol) * TILE;
    for (int k = 0; k < n; k += TILE) {
        // 1) load a 16x16 tile of A and of B into fragments
        wmma::load_matrix_sync(aFrag, aRow + k, n);
        wmma::load_matrix_sync(bFrag, bCol + size_t(k) * p, p);
        // 2) accFrag = aFrag * bFrag + accFrag on the Tensor Cores
        wmma::mma_sync(accFrag, aFrag, bFrag, accFrag);
    }
    // 3) store the FP32 result tile
    wmma::store_matrix_sync(c + size_t(tileRow) * TILE * p + size_t(tileCol) * TILE,
                            accFrag, p, wmma::mem_row_major);
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

static int roundUp(int value, int multiple) { return (value + multiple - 1) / multiple * multiple; }

// Uniform random doubles in [0, 1). They are not exactly representable in FP16 or FP32,
// so the conversion and accumulation errors are visible in the accuracy figures.
static std::vector<double> randomMatrix(size_t size, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> x(size);
    for (double& v : x) v = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    return x;
}

static void cpuGemm(const std::vector<double>& a, const std::vector<double>& b,
                    std::vector<double>& c, int m, int n, int p) {
    std::fill(c.begin(), c.end(), 0.0);
    for (int i = 0; i < m; ++i) {              // i-k-j order, as in HW2
        for (int k = 0; k < n; ++k) {
            const double aik = a[size_t(i) * n + k];
            for (int j = 0; j < p; ++j) {
                c[size_t(i) * p + j] += aik * b[size_t(k) * p + j];
            }
        }
    }
}

struct Error {
    double maxRel = NAN, maxElem = NAN, meanElem = NAN;
};

// out is a row-major matrix with leading dimension ld >= p; ref is m x p.
static Error compare(const std::vector<double>& ref, const std::vector<float>& out,
                     int m, int p, int ld) {
    double maxDiff = 0.0, maxRef = 0.0, maxElem = 0.0, sumElem = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            const double r = ref[size_t(i) * p + j];
            const double diff = std::fabs(double(out[size_t(i) * ld + j]) - r);
            const double elem = diff / std::max(std::fabs(r), 1e-300);
            // A NaN sticks once seen (std::max would silently drop it).
            if (std::isnan(diff) || diff > maxDiff) maxDiff = diff;
            if (std::isnan(elem) || elem > maxElem) maxElem = elem;
            maxRef = std::max(maxRef, std::fabs(r));
            sumElem += elem;
        }
    }
    Error e;
    e.maxRel = maxDiff / maxRef;
    e.maxElem = maxElem;
    e.meanElem = sumElem / (double(m) * p);
    return e;
}

// Warm-up launch plus `reps` individually timed launches; returns the median in ms,
// or -1 when reps == 0 (exactly one launch).
template <typename Launch>
static double timeKernel(int reps, Launch launch) {
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    if (reps == 0) return -1.0;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> times(reps);
    for (float& t : times) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&t, start, stop));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return (double(times[(reps - 1) / 2]) + times[reps / 2]) / 2.0;
}

static void report(int m, int n, int p, const char* kernel, int threads, double ms,
                   const Error& e) {
    printf("%-14s threads/block %4d: %12.4f ms", kernel, threads, ms);
    if (!std::isnan(e.maxRel)) {
        printf("   max rel err %.3e   elementwise max %.3e mean %.3e", e.maxRel, e.maxElem,
               e.meanElem);
    }
    printf("\n");
    printf("CSV,%d,%d,%d,%s,%d,%.6f,%.6e,%.6e,%.6e\n", m, n, p, kernel, threads, ms, e.maxRel,
           e.maxElem, e.meanElem);
    fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s m n p [reps] [threadsPerBlock ...]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int m = atoi(argv[1]), n = atoi(argv[2]), p = atoi(argv[3]);
    const int reps = argc > 4 ? atoi(argv[4]) : 10;
    if (m < 1 || n < 1 || p < 1 || reps < 0) {
        fprintf(stderr, "m, n, p must be positive and reps >= 0\n");
        return EXIT_FAILURE;
    }
    std::vector<int> threadList;
    for (int i = 5; i < argc; ++i) {
        const int t = atoi(argv[i]);
        if (t < WARP || t > 1024 || t % WARP != 0) {
            fprintf(stderr, "threadsPerBlock must be a multiple of 32 in [32, 1024]: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
        threadList.push_back(t);
    }
    if (threadList.empty()) threadList.push_back(256);
    const bool useCpu = getenv("NOCPU") == nullptr;

    const int pm = roundUp(m, TILE), pn = roundUp(n, TILE), pp = roundUp(p, TILE);
    const size_t fragments = size_t(pm / TILE) * (pp / TILE);   // output tiles = warps
    const size_t mmaOps = fragments * (pn / TILE);

    printf("Matrix multiplication: A(%d x %d) * B(%d x %d) = C(%d x %d)\n", m, n, n, p, m, p);
    printf("WMMA fragments: A 16x16 FP16, B 16x16 FP16, accumulator 16x16 FP32 (M=N=K=16)\n");
    printf("Warps (C tiles) %zu, each with 3 fragments = %zu fragment objects\n", fragments,
           3 * fragments);
    printf("A loads %zu, B loads %zu, mma_sync calls %zu, accumulator stores %zu\n", mmaOps,
           mmaOps, mmaOps, fragments);

    const std::vector<double> a = randomMatrix(size_t(m) * n, 2360);
    const std::vector<double> b = randomMatrix(size_t(n) * p, 2361);
    std::vector<double> ref;
    if (useCpu) {
        ref.resize(size_t(m) * p);
        const auto t0 = std::chrono::steady_clock::now();
        cpuGemm(a, b, ref, m, n, p);
        const auto t1 = std::chrono::steady_clock::now();
        report(m, n, p, "cpu_fp64", 0, std::chrono::duration<double, std::milli>(t1 - t0).count(),
               Error{});
    }

    double *dA = nullptr, *dB = nullptr;
    float *sA = nullptr, *sB = nullptr, *dC = nullptr;
    half *hA = nullptr, *hB = nullptr;
    const size_t cCount = size_t(pm) * pp;
    CUDA_CHECK(cudaMalloc(&dA, a.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, b.size() * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&sA, a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&sB, b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&hA, size_t(pm) * pn * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&hB, size_t(pn) * pp * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dC, cCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice));

    auto convertGrid = [](size_t count) {
        return static_cast<int>((count + CONVERT_THREADS - 1) / CONVERT_THREADS);
    };
    const double toFloatMs = timeKernel(reps, [&] {
        convert_matrix<<<convertGrid(a.size()), CONVERT_THREADS>>>(dA, sA, m, n, m, n);
        convert_matrix<<<convertGrid(b.size()), CONVERT_THREADS>>>(dB, sB, n, p, n, p);
    });
    report(m, n, p, "convert_fp32", CONVERT_THREADS, toFloatMs, Error{});
    const double toHalfMs = timeKernel(reps, [&] {
        convert_matrix<<<convertGrid(size_t(pm) * pn), CONVERT_THREADS>>>(dA, hA, m, n, pm, pn);
        convert_matrix<<<convertGrid(size_t(pn) * pp), CONVERT_THREADS>>>(dB, hB, n, p, pn, pp);
    });
    report(m, n, p, "convert_fp16", CONVERT_THREADS, toHalfMs, Error{});

    int failures = 0;
    std::vector<float> out;

    // Downloads C (rows of `ld` floats) and compares it with the FP64 reference.
    // `limit` is a coarse sanity bound that only catches wrong results.
    auto check = [&](int ld, size_t count, double limit) {
        out.assign(count, 0.0f);
        CUDA_CHECK(cudaMemcpy(out.data(), dC, count * sizeof(float), cudaMemcpyDeviceToHost));
        Error e;
        if (useCpu) {
            e = compare(ref, out, m, p, ld);
            if (!(e.maxRel <= limit)) {
                printf("FAIL: error above the sanity bound %.1e\n", limit);
                ++failures;
            }
        }
        return e;
    };
    // Poison C with NaN so that an entry a kernel does not write cannot pass.
    auto poison = [&] { CUDA_CHECK(cudaMemset(dC, 0xff, cCount * sizeof(float))); };

    {   // gemm(), 16x16 block
        const dim3 block(16, 16);
        const dim3 grid((p + 15) / 16, (m + 15) / 16);
        poison();
        const double ms = timeKernel(reps, [&] { gemm<<<grid, block>>>(sA, sB, dC, m, n, p); });
        report(m, n, p, "gemm", 256, ms, check(p, size_t(m) * p, 1e-3));
    }
    {   // tiled_gemm(), 32x32 block
        const dim3 block(TILED, TILED);
        const dim3 grid((p + TILED - 1) / TILED, (m + TILED - 1) / TILED);
        const size_t shmem = 2 * size_t(TILED) * TILED * sizeof(float);
        poison();
        const double ms = timeKernel(reps, [&] {
            tiled_gemm<<<grid, block, shmem>>>(sA, sB, dC, m, n, p, TILED, TILED);
        });
        report(m, n, p, "tiled_gemm", TILED * TILED, ms, check(p, size_t(m) * p, 1e-3));
    }
    for (const int threads : threadList) {
        const int warpsPerBlock = threads / WARP;
        const int grid = static_cast<int>((fragments + warpsPerBlock - 1) / warpsPerBlock);
        poison();
        const double ms = timeKernel(reps, [&] {
            wmma_gemm<<<grid, threads>>>(hA, hB, dC, pm, pn, pp);
        });
        report(m, n, p, "wmma_gemm", threads, ms, check(pp, cCount, 5e-2));
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(sA));
    CUDA_CHECK(cudaFree(sB));
    CUDA_CHECK(cudaFree(hA));
    CUDA_CHECK(cudaFree(hB));
    CUDA_CHECK(cudaFree(dC));
    if (failures) printf("%d result check(s) FAILED\n", failures);
    else if (useCpu) printf("All result checks PASSED\n");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
