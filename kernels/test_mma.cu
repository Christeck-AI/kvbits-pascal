// Synthetic correctness test for the sm_60 mma emulations in online_sm60.cu.
// Builds A(16x16 f16) x B(16x8 f16) and A2(16x8 f32) x B2(8x8 f32) fragments
// exactly per PTX layout, runs one warp, compares vs CPU reference.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <random>

__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tgp = lane & 3;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int src_a = gid * 4 + ((k >> 1) & 3);
        uint32_t a_top_p = __shfl_sync(0xffffffffu, (k < 8) ? a[0] : a[2], src_a);
        uint32_t a_bot_p = __shfl_sync(0xffffffffu, (k < 8) ? a[1] : a[3], src_a);
        __half2 at2 = *reinterpret_cast<__half2*>(&a_top_p);
        __half2 ab2 = *reinterpret_cast<__half2*>(&a_bot_p);
        float a_top = __half2float((k & 1) ? at2.y : at2.x);
        float a_bot = __half2float((k & 1) ? ab2.y : ab2.x);
        uint32_t b0_p = __shfl_sync(0xffffffffu, (k < 8) ? b[0] : b[1], (tgp * 2) * 4 + ((k >> 1) & 3));
        uint32_t b1_p = __shfl_sync(0xffffffffu, (k < 8) ? b[0] : b[1], (tgp * 2 + 1) * 4 + ((k >> 1) & 3));
        __half2 bb0 = *reinterpret_cast<__half2*>(&b0_p);
        __half2 bb1 = *reinterpret_cast<__half2*>(&b1_p);
        float bv0 = __half2float((k & 1) ? bb0.y : bb0.x);
        float bv1 = __half2float((k & 1) ? bb1.y : bb1.x);
        d[0] = fmaf(a_top, bv0, d[0]);
        d[1] = fmaf(a_top, bv1, d[1]);
        d[2] = fmaf(a_bot, bv0, d[2]);
        d[3] = fmaf(a_bot, bv1, d[3]);
    }
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2, tgp = lane & 3;
    float af[4], bf[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) af[i] = __uint_as_float(a[i]);
    #pragma unroll
    for (int i = 0; i < 2; ++i) bf[i] = __uint_as_float(b[i]);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int src_a = gid * 4 + (k & 3);
        float a_top = __shfl_sync(0xffffffffu, (k < 4) ? af[0] : af[2], src_a);
        float a_bot = __shfl_sync(0xffffffffu, (k < 4) ? af[1] : af[3], src_a);
        float b0 = __shfl_sync(0xffffffffu, (k < 4) ? bf[0] : bf[1], (tgp * 2) * 4 + (k & 3));
        float b1 = __shfl_sync(0xffffffffu, (k < 4) ? bf[0] : bf[1], (tgp * 2 + 1) * 4 + (k & 3));
        d[0] = fmaf(a_top, b0, d[0]);
        d[1] = fmaf(a_top, b1, d[1]);
        d[2] = fmaf(a_bot, b0, d[2]);
        d[3] = fmaf(a_bot, b1, d[3]);
    }
}

__global__ void test_kernel(const __half* A, const __half* B,
                            const float* A2, const float* B2,
                            float* C, float* C2) {
    int lane = threadIdx.x & 31;
    int gid = lane >> 2, tgp = lane & 3;
    auto pack = [](__half x, __half y) {
        __half2 h = __halves2half2(x, y);
        return *reinterpret_cast<uint32_t*>(&h);
    };
    uint32_t a[4], b[2];
    a[0] = pack(A[gid * 16 + tgp * 2],     A[gid * 16 + tgp * 2 + 1]);
    a[1] = pack(A[(gid + 8) * 16 + tgp * 2], A[(gid + 8) * 16 + tgp * 2 + 1]);
    a[2] = pack(A[gid * 16 + tgp * 2 + 8], A[gid * 16 + tgp * 2 + 9]);
    a[3] = pack(A[(gid + 8) * 16 + tgp * 2 + 8], A[(gid + 8) * 16 + tgp * 2 + 9]);
    b[0] = pack(B[(tgp * 2) * 8 + gid],     B[(tgp * 2 + 1) * 8 + gid]);
    b[1] = pack(B[(tgp * 2 + 8) * 8 + gid], B[(tgp * 2 + 9) * 8 + gid]);
    float d[4] = {0, 0, 0, 0};
    mma_m16n8k16(d, a, b);
    C[gid * 8 + tgp * 2] = d[0]; C[gid * 8 + tgp * 2 + 1] = d[1];
    C[(gid + 8) * 8 + tgp * 2] = d[2]; C[(gid + 8) * 8 + tgp * 2 + 1] = d[3];

    uint32_t a2[4], b2[2];
    a2[0] = __float_as_uint(A2[gid * 8 + tgp]);
    a2[1] = __float_as_uint(A2[(gid + 8) * 8 + tgp]);
    a2[2] = __float_as_uint(A2[gid * 8 + tgp + 4]);
    a2[3] = __float_as_uint(A2[(gid + 8) * 8 + tgp + 4]);
    b2[0] = __float_as_uint(B2[tgp * 8 + gid]);
    b2[1] = __float_as_uint(B2[(tgp + 4) * 8 + gid]);
    float d2[4] = {0, 0, 0, 0};
    mma_tf32_m16n8k8(d2, a2, b2);
    C2[gid * 8 + tgp * 2] = d2[0]; C2[gid * 8 + tgp * 2 + 1] = d2[1];
    C2[(gid + 8) * 8 + tgp * 2] = d2[2]; C2[(gid + 8) * 8 + tgp * 2 + 1] = d2[3];
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    __half A[256], B[128];
    float A2[128], B2[64], C[128], C2[128];
    for (auto& x : A) x = __float2half(dist(rng));
    for (auto& x : B) x = __float2half(dist(rng));
    for (auto& x : A2) x = dist(rng);
    for (auto& x : B2) x = dist(rng);
    __half *dA, *dB; float *dA2, *dB2, *dC, *dC2;
    cudaMalloc(&dA, sizeof A); cudaMalloc(&dB, sizeof B);
    cudaMalloc(&dA2, sizeof A2); cudaMalloc(&dB2, sizeof B2);
    cudaMalloc(&dC, sizeof C); cudaMalloc(&dC2, sizeof C2);
    cudaMemcpy(dA, A, sizeof A, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, sizeof B, cudaMemcpyHostToDevice);
    cudaMemcpy(dA2, A2, sizeof A2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB2, B2, sizeof B2, cudaMemcpyHostToDevice);
    test_kernel<<<1, 32>>>(dA, dB, dA2, dB2, dC, dC2);
    auto err = cudaDeviceSynchronize();
    printf("cuda err: %s\n", cudaGetErrorString(err));
    cudaMemcpy(C, dC, sizeof C, cudaMemcpyDeviceToHost);
    cudaMemcpy(C2, dC2, sizeof C2, cudaMemcpyDeviceToHost);
    double max1 = 0, max2 = 0;
    for (int r = 0; r < 16; ++r) for (int c = 0; c < 8; ++c) {
        double s = 0, s2 = 0;
        for (int k = 0; k < 16; ++k) s += (double)__half2float(A[r * 16 + k]) * __half2float(B[k * 8 + c]);
        for (int k = 0; k < 8; ++k) s2 += (double)A2[r * 8 + k] * B2[k * 8 + c];
        max1 = fmax(max1, fabs(s - C[r * 8 + c]));
        max2 = fmax(max2, fabs(s2 - C2[r * 8 + c]));
    }
    printf("m16n8k16 f16  max|err| = %.3e\n", max1);
    printf("m16n8k8  f32  max|err| = %.3e\n", max2);
    printf(max1 < 1e-3 && max2 < 1e-4 ? "PASS\n" : "FAIL\n");
    return 0;
}
