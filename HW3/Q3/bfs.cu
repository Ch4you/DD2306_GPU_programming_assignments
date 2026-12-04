// DD2360 Assignment 3: level-synchronous BFS with the supplied CSR graphs.
#include <cuda/atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "graph.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

using DeviceAtomicInt = cuda::atomic_ref<int, cuda::thread_scope_device>;

__global__ void bfsLevelKernel(const int* rowPtr, const int* colIdx, int* level,
                               int V, int curLevel, int* changed) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) {
        return;
    }

    // A neighbor may discover v while this thread checks the frontier.
    if (DeviceAtomicInt(level[v]).load(cuda::memory_order_relaxed) != curLevel) {
        return;
    }

    bool discovered = false;
    const int end = rowPtr[v + 1];
    for (int i = rowPtr[v]; i < end; ++i) {
        const int u = colIdx[i];
        int unvisited = -1;
        if (DeviceAtomicInt(level[u]).compare_exchange_strong(
                unvisited, curLevel + 1, cuda::memory_order_relaxed)) {
            discovered = true;
        }
    }
    if (discovered) {
        DeviceAtomicInt(*changed).store(1, cuda::memory_order_relaxed);
    }
}

float bfsGPU(const CSRGraph& g, int src, std::vector<int>& level, int& numLevels) {
    int *dRowPtr, *dColIdx, *dLevel, *dChanged;
    const auto rowBytes = g.rowPtr.size() * sizeof(int);
    const auto edgeBytes = g.colIdx.size() * sizeof(int);
    const auto levelBytes = g.V * sizeof(int);
    CUDA_CHECK(cudaMalloc(&dRowPtr, rowBytes));
    CUDA_CHECK(cudaMalloc(&dColIdx, std::max(edgeBytes, sizeof(int))));
    CUDA_CHECK(cudaMalloc(&dLevel, levelBytes));
    CUDA_CHECK(cudaMalloc(&dChanged, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dRowPtr, g.rowPtr.data(), rowBytes, cudaMemcpyHostToDevice));
    if (edgeBytes != 0) {
        CUDA_CHECK(cudaMemcpy(dColIdx, g.colIdx.data(), edgeBytes, cudaMemcpyHostToDevice));
    }

    level.assign(g.V, -1);
    level[src] = 0;
    CUDA_CHECK(cudaMemcpy(dLevel, level.data(), levelBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int threads = 256;
    const int blocks = (g.V - 1) / threads + 1;
    int curLevel = 0;
    int changed = 0;
    const double start = nowMs();
    do {
        CUDA_CHECK(cudaMemsetAsync(dChanged, 0, sizeof(int)));
        bfsLevelKernel<<<blocks, threads>>>(dRowPtr, dColIdx, dLevel, g.V, curLevel, dChanged);
        CUDA_CHECK(cudaGetLastError());
        // The blocking copy orders the next iteration after this kernel completes.
        CUDA_CHECK(cudaMemcpy(&changed, dChanged, sizeof(int), cudaMemcpyDeviceToHost));
        ++curLevel;
    } while (changed != 0);
    const float ms = static_cast<float>(nowMs() - start);
    // The final launch processes the last nonempty frontier and discovers nothing.
    numLevels = curLevel;
    CUDA_CHECK(cudaMemcpy(level.data(), dLevel, levelBytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(dRowPtr));
    CUDA_CHECK(cudaFree(dColIdx));
    CUDA_CHECK(cudaFree(dLevel));
    CUDA_CHECK(cudaFree(dChanged));
    return ms;
}

static double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    const auto middle = times.size() / 2;
    return (times[(times.size() - 1) / 2] + times[middle]) / 2;
}

static void printProfileLevel(const CSRGraph& g, const std::vector<int>& level, int numLevels) {
    std::vector<int> frontierVertices(numLevels, 0);
    std::vector<long long> frontierEdges(numLevels, 0);
    for (int v = 0; v < g.V; ++v) {
        const int depth = level[v];
        if (depth >= 0) {
            ++frontierVertices[depth];
            frontierEdges[depth] += g.rowPtr[v + 1] - g.rowPtr[v];
        }
    }
    const int depth = static_cast<int>(
        std::max_element(frontierEdges.begin(), frontierEdges.end()) - frontierEdges.begin());
    printf("Profile launch: level=%d, frontier=%d, directed_edges=%lld, launch_skip=%d\n",
           depth, frontierVertices[depth], frontierEdges[depth], depth);
}

int main(int argc, char** argv) {
    const char* input = argc > 1 ? argv[1] : "grid";
    int runs = 1;
    if (argc > 2) {
        char* end = nullptr;
        const long value = std::strtol(argv[2], &end, 10);
        if (argc > 3 || end == argv[2] || *end != '\0' || value < 1 || value > 10000) {
            fprintf(stderr, "Usage: %s [grid|rmat] [runs: 1..10000]\n", argv[0]);
            return 1;
        }
        runs = static_cast<int>(value);
    }

    CSRGraph g = loadInput(input);
    if (g.V == 0) {
        return 1;
    }
    const int src = 0;
    int maxDegree = 0;
    for (int v = 0; v < g.V; ++v) {
        maxDegree = std::max(maxDegree, g.rowPtr[v + 1] - g.rowPtr[v]);
    }
    printf("Input %s: %d vertices, %lld directed edges (avg degree %.1f, max degree %d)\n",
           input, g.V, g.E, static_cast<double>(g.E) / g.V, maxDegree);

    std::vector<int> refLevel, gpuLevel;
    std::vector<double> cpuTimes, gpuTimes;
    for (int i = 0; i < runs; ++i) {
        const double start = nowMs();
        const int cpuLevels = bfsCPU(g, src, refLevel);
        const double cpuMs = nowMs() - start;
        int gpuLevels = 0;
        const float gpuMs = bfsGPU(g, src, gpuLevel, gpuLevels);

        const auto reached = std::count_if(refLevel.begin(), refLevel.end(),
                                           [](int l) { return l >= 0; });
        printf("Run %d/%d\n", i + 1, runs);
        printf("CPU BFS: %9.3f ms, %d levels, %lld vertices reached\n",
               cpuMs, cpuLevels, static_cast<long long>(reached));
        printf("GPU BFS: %9.3f ms, %d levels\n", gpuMs, gpuLevels);
        if (cpuLevels != gpuLevels || !verify(refLevel, gpuLevel)) {
            printf("Result: FAIL\n");
            return 1;
        }
        printf("Result: PASS\n");
        cpuTimes.push_back(cpuMs);
        gpuTimes.push_back(gpuMs);
    }

    const double cpuMedian = median(cpuTimes);
    const double gpuMedian = median(gpuTimes);
    printf("Median of %d: CPU %.3f ms, GPU %.3f ms, CPU/GPU %.3fx\n",
           runs, cpuMedian, gpuMedian, cpuMedian / gpuMedian);
    const int numLevels = *std::max_element(refLevel.begin(), refLevel.end()) + 1;
    printProfileLevel(g, refLevel, numLevels);
    return 0;
}
