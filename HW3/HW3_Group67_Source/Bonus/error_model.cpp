// CPU replay of the wmma_gemm() error on 3000 sampled entries per case, using the same
// inputs (std::mt19937_64, seeds 2360 and 2361) as hw3_wmma_gemm.cu. This is a model,
// not a GPU measurement.
//
//   input only : A and B rounded to FP16, products summed in FP64
//   trunc g=4  : as above, but accumulated in FP32 with round-toward-zero,
//                one addition per 4 products (the grouping is a fitted parameter)
//
// Build and run:  clang++ -O2 -std=c++17 error_model.cpp -o error_model && ./error_model

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#if defined(__aarch64__)
using Half = __fp16;
#else
using Half = _Float16;
#endif

static std::vector<double> randomMatrix(size_t size, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> x(size);
    for (double& v : x) v = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    return x;
}

static double toHalf(double v) { return static_cast<float>(static_cast<Half>(static_cast<float>(v))); }

static float towardZero(double s) {
    float r = static_cast<float>(s);
    if (std::fabs(static_cast<double>(r)) > std::fabs(s)) r = std::nextafterf(r, 0.0f);
    return r;
}

int main() {
    const int cases[][3] = {{512, 512, 512},    {1024, 1024, 1024}, {2048, 2048, 2048},
                            {4096, 4096, 4096}, {8192, 8192, 8192}, {1024, 2048, 1024}};
    const int samples = 3000, group = 4;
    printf("m,n,p,mean_rel_err_input_only,mean_rel_err_trunc_g4\n");
    for (const auto& c : cases) {
        const int m = c[0], n = c[1], p = c[2];
        const auto a = randomMatrix(size_t(m) * n, 2360);
        const auto b = randomMatrix(size_t(n) * p, 2361);
        std::mt19937 pick(1);
        double inputOnly = 0.0, truncated = 0.0;
        for (int s = 0; s < samples; ++s) {
            const int i = pick() % m;
            const int j = pick() % p;
            double ref = 0.0, exact = 0.0;
            float acc = 0.0f;
            for (int k0 = 0; k0 < n; k0 += group) {
                double part = 0.0;
                for (int k = k0; k < k0 + group; ++k) {
                    const double x = a[size_t(i) * n + k], y = b[size_t(k) * p + j];
                    ref += x * y;
                    part += toHalf(x) * toHalf(y);
                }
                exact += part;
                acc = towardZero(static_cast<double>(acc) + part);
            }
            inputOnly += std::fabs(exact - ref) / ref;
            truncated += std::fabs(acc - ref) / ref;
        }
        printf("%d,%d,%d,%.3e,%.3e\n", m, n, p, inputOnly / samples, truncated / samples);
        fflush(stdout);
    }
}
