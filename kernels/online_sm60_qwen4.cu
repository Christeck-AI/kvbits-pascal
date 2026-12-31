// KVBits-Pascal phase 4b: generalized decode-attention kernel for Qwen4 geometry.
// Per QSA layer: Hq=16, Hkv=2, head_dim=256, partial RoPE 64 (NEOX, theta 1e7).
// Reads joint int4 codes z (r vars/token, r=2048 or 1024, byte j = vars 2j,2j+1,
// nibble q in 0..15, z = 2q-15) plus exact sink/window rows, and computes
//   score_h(i) = qt_h . z_i + cst_h(pos_i),  qt_h = D_K[g]^T q_h,
//   cst_h(pos) = q_h . (centre_K[g] + rope_mu_K[g](pos)),  g = h/8
//   u_h = sum_i p_h(i) z_i,  out_h = D_V[g] u_h + centre_V[g]   (merged with exact rows)
// which is exactly attention over the 4a reconstruction
//   Khat = z D_K + centre_K + rope_mu,  Vhat = z D_V + centre_V.
// Pipeline: prep_qt + prep_cst -> score -> softmax -> value -> exact -> epilogue.
// All fp32 accumulation; codes unpacked on the fly. sm_60, no tensor cores.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#define HQ 16
#define HKV 2
#define HD 256
#define ROPE_D 64

// ---------- prep: qt[h][j] = sum_d q[h][d] * DKt[g][d][j] ----------
// DKt is the codec D_K transposed once at load: [HKV][HD][r] fp16.
template<int R>
__global__ void k_prep_qt(const float* __restrict__ q, const __half* __restrict__ DKt,
                          __half* __restrict__ qt) {
    const int h = blockIdx.y, g = h >> 3;
    const int j = blockIdx.x * 256 + threadIdx.x;
    float a0 = 0.f, a1 = 0.f;
    for (int d = 0; d < HD; d += 2) {
        a0 += q[h * HD + d]     * __half2float(DKt[((size_t)g * HD + d) * R + j]);
        a1 += q[h * HD + d + 1] * __half2float(DKt[((size_t)g * HD + d + 1) * R + j]);
    }
    qt[h * R + j] = __float2half(a0 + a1);
}

// ---------- prep: cst[i][h] = q_h . (centre_K[g] + rope_mu_g(pos_i)) ----------
// alpha/beta form: q[0:64].rot(mu,pos) = sum_k alpha_k cos(pos*f_k) + beta_k sin(pos*f_k)
// alpha_k = q_k mu_k + q_{k+32} mu_{k+32}; beta_k = q_{k+32} mu_k - q_k mu_{k+32}
// f_k = 1e7^(-2k/64). Angle reduced in double for k<8 (large angle), float after.
__global__ void k_prep_cst(const float* __restrict__ q, const float* __restrict__ centreK,
                           const float* __restrict__ mu, const int* __restrict__ pos,
                           int n, float* __restrict__ cst) {
    __shared__ float alpha[32][HQ], beta[32][HQ], cdot[HQ];
    __shared__ double freq[32];
    __shared__ __half cosT[128][32], sinT[128][32];
    if (threadIdx.x < HQ) {
        const int h = threadIdx.x, g = h >> 3;
        float cd = 0.f;
        for (int d = 0; d < HD; ++d) cd += q[h * HD + d] * centreK[g * HD + d];
        cdot[h] = cd;
        for (int k = 0; k < 32; ++k) {
            const float q0 = q[h * HD + k], q1 = q[h * HD + 32 + k];
            const float m0 = mu[g * 64 + k], m1 = mu[g * 64 + 32 + k];
            alpha[k][h] = q0 * m0 + q1 * m1;
            beta[k][h] = q1 * m0 - q0 * m1;
        }
    }
    if (threadIdx.x < 32) freq[threadIdx.x] = pow(1e7, -2.0 * threadIdx.x / 64.0);
    __syncthreads();
    const int i0 = blockIdx.x * 128;
    const int cnt = min(128, n - i0);
    // cos/sin table: 256 threads, each fills 16 (i,k) pairs
    for (int idx = threadIdx.x; idx < cnt * 32; idx += 256) {
        const int i = idx >> 5, k = idx & 31;
        const int p = pos ? pos[i0 + i] : (i0 + i);
        float s, c;
        if (k < 8) {
            const double a = (double)p * freq[k];
            const double ang = a - rint(a * 0.15915494309189535) * 6.283185307179586;
            __sincosf((float)ang, &s, &c);
        } else {
            const float ang = (float)p * (float)freq[k];
            __sincosf(ang, &s, &c);
        }
        cosT[i][k] = __float2half(c);
        sinT[i][k] = __float2half(s);
    }
    __syncthreads();
    // cst: thread per (i,h) pair, 128*16/256 = 8 each
    for (int idx = threadIdx.x; idx < cnt * HQ; idx += 256) {
        const int i = idx >> 4, h = idx & 15;
        float acc = cdot[h];
        #pragma unroll
        for (int k = 0; k < 32; ++k)
            acc += alpha[k][h] * __half2float(cosT[i][k]) + beta[k][h] * __half2float(sinT[i][k]);
        cst[(size_t)(i0 + i) * HQ + h] = acc;
    }
}

// ---------- score: S[h][i] = scale * (qt_h . z_i + cst[i][h]) ----------
// Block: 64 tokens. Codes tile in smem in var-chunks of 512 vars (256 B/token).
template<int R>
__global__ void k_score(const uint8_t* __restrict__ codes, const int* __restrict__ idx,
                        const __half* __restrict__ qt, const float* __restrict__ cst,
                        int n, float scale, float* __restrict__ S) {
    __shared__ uint8_t tile[16][256];
    __shared__ half2 qtT[256][HQ];
    const int i0 = blockIdx.x * 16;
    const int cnt = min(16, n - i0);
    const int t = threadIdx.x >> 4;        // token in tile 0..15
    const int h = threadIdx.x & 15;        // head
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int chunk = 0; chunk < R / 512; ++chunk) {
        const int total32 = cnt * 64;
        for (int u = threadIdx.x; u < total32; u += 256) {
            const int tok = u >> 6, byte4 = (u & 63) * 4;
            const int src = idx ? idx[i0 + tok] : (i0 + tok);
            const uint32_t v = *reinterpret_cast<const uint32_t*>(
                codes + (size_t)src * (R / 2) + chunk * 256 + byte4);
            *reinterpret_cast<uint32_t*>(&tile[tok][byte4]) = v;
        }
        for (int u = threadIdx.x; u < 256 * HQ; u += 256) {
            const int b = u >> 4, hh = u & 15;
            qtT[b][hh] = *reinterpret_cast<const half2*>(qt + hh * R + chunk * 512 + 2 * b);
        }
        __syncthreads();
        if (t < cnt) {
            #pragma unroll 4
            for (int b = 0; b < 256; b += 4) {
                #define STEP(B, ACC) { \
                    const uint8_t byte = tile[t][b + B]; \
                    half2 hv = qtT[b + B][h]; \
                    float2 fv = __half22float2(hv); \
                    ACC += (2.f * (byte & 15) - 15.f) * fv.x + (2.f * (byte >> 4) - 15.f) * fv.y; }
                STEP(0, acc0) STEP(1, acc1) STEP(2, acc2) STEP(3, acc3)
                #undef STEP
            }
        }
        __syncthreads();
    }
    if (t < cnt)
        S[(size_t)h * n + i0 + t] = scale * (acc0 + acc1 + acc2 + acc3 + cst[(size_t)(i0 + t) * HQ + h]);
}

// ---------- softmax per head over n: p[h][i] = exp(S - m_h), partials m_h, l_h ----------
__global__ void k_softmax(const float* __restrict__ S, int n,
                          __half* __restrict__ P, float* __restrict__ ml) {
    const int h = blockIdx.x;
    const float* row = S + (size_t)h * n;
    __shared__ float red[256];
    float m = -1e30f;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    m = red[0]; __syncthreads();
    float l = 0.f;
    __half* prow = P + (size_t)h * n;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float e = expf(row[i] - m);
        prow[i] = __float2half(e);
        l += e;
    }
    red[threadIdx.x] = l; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) { ml[h * 2] = m; ml[h * 2 + 1] = red[0]; }
}

// ---------- value: u[h][j] = sum_i P[h][i] * z_i[j] ----------
// Block: 4 heads x var-chunk 512. Thread: 1 head x 32 vars (16 bytes).
template<int R>
__global__ void k_value(const uint8_t* __restrict__ codes, const int* __restrict__ idx,
                        const __half* __restrict__ P, int n, int splits, float* __restrict__ U) {
    __shared__ uint8_t tile[64][256];
    __shared__ __half ptile[4][64];
    const int h0 = blockIdx.y * 4;
    const int chunk = blockIdx.x;               // var chunk of 512
    const int h = h0 + (threadIdx.x >> 6);      // 4 heads
    const int vg = threadIdx.x & 63;            // 64 var-groups of 8 vars (4 bytes)
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const int lo = (int)((long)blockIdx.z * n / splits);
    const int hi = (int)((long)(blockIdx.z + 1) * n / splits);
    for (int i0 = lo; i0 < hi; i0 += 64) {
        const int cnt = min(64, hi - i0);
        const int total32 = cnt * 64;
        for (int u = threadIdx.x; u < total32; u += 256) {
            const int tok = u >> 6, byte4 = (u & 63) * 4;
            const int src = idx ? idx[i0 + tok] : (i0 + tok);
            const uint32_t v = *reinterpret_cast<const uint32_t*>(
                codes + (size_t)src * (R / 2) + chunk * 256 + byte4);
            *reinterpret_cast<uint32_t*>(&tile[tok][byte4]) = v;
        }
        if (threadIdx.x < 256) {
            const int hh = threadIdx.x >> 6, i = threadIdx.x & 63;
            ptile[hh][i] = (i < cnt) ? P[(size_t)(h0 + hh) * n + i0 + i] : __float2half(0.f);
        }
        __syncthreads();
        const int hl = threadIdx.x >> 6;
        #pragma unroll 8
        for (int i = 0; i < 64; ++i) {
            if (i >= cnt) break;
            const float p = __half2float(ptile[hl][i]);
            if (p == 0.f) continue;
            const uint32_t w = *reinterpret_cast<const uint32_t*>(&tile[i][vg * 4]);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t byte = (w >> (8 * b)) & 0xff;
                acc[2 * b]     += p * (2.f * (byte & 15) - 15.f);
                acc[2 * b + 1] += p * (2.f * (byte >> 4) - 15.f);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        U[((size_t)blockIdx.z * HQ + h) * R + chunk * 512 + vg * 8 + j] = acc[j];
}

// ---------- reduce value splits: Ufinal[h][j] = sum_s Upart[s][h][j] ----------
template<int R>
__global__ void k_reduce_u(const float* __restrict__ Upart, int splits, float* __restrict__ U) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= HQ * R) return;
    float a = 0.f;
    for (int s = 0; s < splits; ++s) a += Upart[(size_t)s * HQ * R + idx];
    U[idx] = a;
}

// ---------- exact rows partials: per head m_e, l_e, acc_e[256] ----------
// Kx/Vx: [E][HKV][HD] fp16 exact rows (sinks+window). One block per head.
__global__ void k_exact(const float* __restrict__ q, const __half* __restrict__ Kx,
                        const __half* __restrict__ Vx, int E, float scale,
                        float* __restrict__ ml_e, float* __restrict__ acc_e) {
    const int h = blockIdx.x, g = h >> 3;
    __shared__ float scores[1024];
    __shared__ float red[256];
    // scores: thread per row chunk
    for (int i = threadIdx.x; i < E; i += 256) {
        const __half* krow = Kx + ((size_t)i * HKV + g) * HD;
        float a = 0.f;
        for (int d = 0; d < HD; d += 2) {
            half2 hv = *reinterpret_cast<const half2*>(krow + d);
            float2 fv = __half22float2(hv);
            a += q[h * HD + d] * fv.x + q[h * HD + d + 1] * fv.y;
        }
        scores[i] = scale * a;
    }
    __syncthreads();
    float m = -1e30f;
    for (int i = threadIdx.x; i < E; i += 256) m = fmaxf(m, scores[i]);
    red[threadIdx.x] = m; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    m = red[0]; __syncthreads();
    float l = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) {
        const float e = expf(scores[i] - m);
        scores[i] = e;
        l += e;
    }
    red[threadIdx.x] = l; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) { ml_e[h * 2] = m; ml_e[h * 2 + 1] = red[0]; }
    // acc_e[h][d] = sum_i p_i Vx[i][g][d]; thread per d
    const int d = threadIdx.x;
    float a = 0.f;
    for (int i = 0; i < E; ++i)
        a += scores[i] * __half2float(Vx[((size_t)i * HKV + g) * HD + d]);
    acc_e[h * HD + d] = a;
}

// ---------- epilogue: merge code + exact partials, out[h][d] ----------
// out = [wc*(DVt[g][d].u_h + centreV[g][d]*l_c) + we*acc_e[h][d]] / [wc*l_c + we*l_e]
// wc = exp(m_c - m), we = exp(m_e - m), m = max(m_c, m_e). E=0 -> we=0.
template<int R>
__global__ void k_epilogue_part(const float* __restrict__ U, const __half* __restrict__ DVt,
                                float* __restrict__ part) {
    // grid (HQ, JSPLIT=16), thread d; part[split][h][d] = sum_{j in split} u_h[j] DVt[g][d][j]
    const int h = blockIdx.x, g = h >> 3, d = threadIdx.x;
    const int j0 = blockIdx.y * (R / 16), j1 = j0 + R / 16;
    const __half* drow = DVt + ((size_t)g * HD + d) * R;
    const float* u = U + (size_t)h * R;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int j = j0; j < j1; j += 8) {
        #define ESTEP(J, ACC) { \
            half2 hv = *reinterpret_cast<const half2*>(drow + j + J); \
            float2 fv = __half22float2(hv); \
            ACC += u[j + J] * fv.x + u[j + J + 1] * fv.y; }
        ESTEP(0, a0) ESTEP(2, a1) ESTEP(4, a2) ESTEP(6, a3)
        #undef ESTEP
    }
    part[((size_t)blockIdx.y * HQ + h) * HD + d] = a0 + a1 + a2 + a3;
}

__global__ void k_epilogue_merge(const float* __restrict__ part, const float* __restrict__ centreV,
                                 const float* __restrict__ ml_c, const float* __restrict__ ml_e,
                                 const float* __restrict__ acc_e, int E, float* __restrict__ out) {
    const int h = blockIdx.x, g = h >> 3, d = threadIdx.x;
    const float mc = ml_c[h * 2], lc = ml_c[h * 2 + 1];
    float me = -1e30f, le = 0.f;
    if (E > 0) { me = ml_e[h * 2]; le = ml_e[h * 2 + 1]; }
    const float m = fmaxf(mc, me);
    const float wc = expf(mc - m), we = (E > 0) ? expf(me - m) : 0.f;
    float a = 0.f;
    for (int s = 0; s < 16; ++s) a += part[((size_t)s * HQ + h) * HD + d];
    const float num = wc * (a + centreV[g * HD + d] * lc) + we * acc_e[h * HD + d];
    out[h * HD + d] = num / (wc * lc + we * le);
}

extern "C" {

// Full per-layer decode attention over codes + exact rows.
// codes [S][r/2] u8; idx/pos [n] i32 or null (dense 0..n-1, pos=idx or i);
// q [16][256] f32 post-RoPE; DKt/DVt [2][256][r] f16 transposed codec D slices;
// centreK/centreV [2][256] f32; mu [2][64] f32; Kx/Vx [E][2][256] f16 or null;
// workspace: qt [16*r] f16, cst [n*16] f32, S [16*n] f32, P [16*n] f16,
//            U [33*16*r] f32 (32 split partials + final), ml [16*2] f32, ml_e [16*2] f32, acc_e [16*256] f32
// out [16][256] f32. Returns 0 ok, -1 bad r.
int launch_qwen4_attn(int r, const void* codes, const void* idx, const void* pos,
                      const void* q, const void* DKt, const void* DVt,
                      const void* centreK, const void* centreV, const void* mu,
                      const void* Kx, const void* Vx, int n, int E, float scale,
                      void* qt, void* cst, void* S, void* P, void* U,
                      void* ml, void* ml_e, void* acc_e, void* out, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    const uint8_t* cd = (const uint8_t*)codes;
    const int* ix = (const int*)idx;
    const int* ps = (const int*)pos ? (const int*)pos : ix;
    if (r != 2048 && r != 1024) return -1;
    dim3 qtgrid(r / 256, HQ);
    if (r == 2048) k_prep_qt<2048><<<qtgrid, 256, 0, st>>>((const float*)q, (const __half*)DKt, (__half*)qt);
    else           k_prep_qt<1024><<<qtgrid, 256, 0, st>>>((const float*)q, (const __half*)DKt, (__half*)qt);
    k_prep_cst<<<(n + 127) / 128, 256, 0, st>>>((const float*)q, (const float*)centreK,
                                                (const float*)mu, ps, n, (float*)cst);
    if (r == 2048) k_score<2048><<<(n + 15) / 16, 256, 0, st>>>(cd, ix, (const __half*)qt, (const float*)cst, n, scale, (float*)S);
    else           k_score<1024><<<(n + 15) / 16, 256, 0, st>>>(cd, ix, (const __half*)qt, (const float*)cst, n, scale, (float*)S);
    k_softmax<<<HQ, 256, 0, st>>>((const float*)S, n, (__half*)P, (float*)ml);
    const int splits = n >= 16384 ? 32 : n >= 4096 ? 16 : n >= 1024 ? 8 : 1;
    dim3 vgrid(r / 512, HQ / 4, splits);
    if (r == 2048) k_value<2048><<<vgrid, 256, 0, st>>>(cd, ix, (const __half*)P, n, splits, (float*)U);
    else           k_value<1024><<<vgrid, 256, 0, st>>>(cd, ix, (const __half*)P, n, splits, (float*)U);
    float* Ufinal = (float*)U + (size_t)32 * HQ * r;
    if (r == 2048) k_reduce_u<2048><<<(HQ * 2048 + 255) / 256, 256, 0, st>>>((const float*)U, splits, Ufinal);
    else           k_reduce_u<1024><<<(HQ * 1024 + 255) / 256, 256, 0, st>>>((const float*)U, splits, Ufinal);
    if (E > 0)
        k_exact<<<HQ, 256, 0, st>>>((const float*)q, (const __half*)Kx, (const __half*)Vx, E, scale,
                                    (float*)ml_e, (float*)acc_e);
    // epilogue partials reuse the U split-partial workspace (dead after reduce)
    dim3 egrid(HQ, 16);
    if (r == 2048) k_epilogue_part<2048><<<egrid, 256, 0, st>>>(Ufinal, (const __half*)DVt, (float*)U);
    else           k_epilogue_part<1024><<<egrid, 256, 0, st>>>(Ufinal, (const __half*)DVt, (float*)U);
    k_epilogue_merge<<<HQ, 256, 0, st>>>((const float*)U, (const float*)centreV,
                                         (const float*)ml, (const float*)ml_e, (const float*)acc_e, E, (float*)out);
    return 0;
}

}  // extern "C"
