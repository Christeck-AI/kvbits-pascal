// KVBits-Pascal phase 2c (sm_60): variant of online_sm60_v2.cu evaluating
// (a) pre-unpacking Z by chunk into smem and (b) more outputs per lane
// (more heads per Z unpack). Phase-2b kernel stays untouched as baseline.
// Implemented (b): score lane = 2 rows x 8 heads, value lane = 16 heads
// x 4 vars (one unpack_u16 per token instead of four). Same smem, same
// accumulation order per output as 2b; only lane ownership changes.
// First remap measured fused ~= 2b: extra QT/P smem loads ate the unpack
// saving. So: score loads QT as float4 per head per chunk (zlo/zhi of
// the 4 pair-steps cached in registers, Z loaded as uint32), and value
// accumulates vacc over HEAD PAIRS (half2 = two heads, one var), so P
// is 8 LDS.32/token from a transposed Pt_smem[t][head] layout.
// PHASE2C_ABLATE_NO_UNPACK_SCORE / _VALUE: timing-only builds that skip
// nibble unpacking (raw bits fed to HFMA2) to measure the unpack ceiling;
// semantics are wrong by construction, never use for correctness.
//
// Phase 2 profile (PHASE2B-KERNEL.md): the fused kernel was 86% of the
// per-layer time at 32K, bound by shuffle-based mma emulation. This variant
// keeps the tile/softmax/reduction/epilogue structure and the external ABI,
// but computes both GEMMs directly with Pascal-native half2 HFMA2:
// - Score: lane owns 4 token rows x 4 heads, k-pairs are adjacent byte
//   columns (lo nibbles = even vars, hi nibbles = odd vars; QT index of a
//   byte column c is c for lo and R2+c for hi). Half2 accumulation in
//   chunks of 4 pair-steps, converted to fp32 s_acc (declared numerics:
//   fp16 partial sums over 16 vars max per chunk component).
// - Value: half2 accumulator over adjacent variable pairs, converted to
//   fp32 U once per tile (probability scale 1024 + L16 fix; see SCALE_UP note).
// - RoPE: each warp sums its frequency slice into s_acc before the
//   existing cross-warp reduction (fp32), instead of warps 0-3 emulating
//   tf32 mma.
// QT layout differs from phase 2: [H, R] head-major (QT[h*R + k]), produced
// directly by the WK bmm in the fast path; only kvbits_sm60.FastDecoder
// calls this library. Aux kernels for the fast path (prep A/B/cst/qs,
// exact sinks/window, select_blocks, epilogue) live at the bottom.
//
// Original upstream design notes follow.
//
// Why this architecture beats both two-pass stock and byte-striped online softmax:
// 1. Head tiling (BH = 16 query heads per CTA) instead of code-stripe tiling (BV = 256):
//    Each CTA processes ALL R2 packed code bytes (R = 2*R2 int4 variables) across NUM_WARPS = R2 / 64 warps
//    (KW = 64 bytes = 128 nibbles per warp). That eliminates the 3x-6x redundant score & RoPE recomputation
//    of byte-striped online softmax while keeping per-thread persistent state at 64 (U) + 32 (QT) = 96 registers
//    (zero register spills and zero stack frame at R2 = 512 and 768).
// 2. Single global/L2 read per CTA via 2-stage cp.async double-buffered shared memory Zp_smem[2][32][R2+16]:
//    Each 32-token tile of packed uint8 codes is fetched once into shared memory and reused in-place for both
//    Step 1 (Score GEMM: Z @ QT) and Step 2 (Value GEMM: P @ Z). Sibling head groups can reuse tiles via
//    L2. No full [B, Hq, S] score tensor is allocated.
// 3. Column-bijection swizzle in Step 2 (col = 32*gh + 4*j + sub):
//    Turns 64 single-byte shared-memory loads into 16 bank-conflict-free 32-bit LDS.U32 loads unpacked via
//    hardware __byte_perm (PRMT), and aligns epilogue global writes to 128-bit float4 vector stores.
// 4. Precision preservation:
//    - Seeds each split's running max m[h] with exact sink/window max Me[h] so tiles never suffer early-tile
//      exponent drift when sink/recent tokens dominate.
//    - Pre-scales probabilities by 2^13 (8192.0) before FP16 Tensor-Core conversion (and divides U by 2^13 at
//      epilogue), extending normal 11-bit FP16 mantissa coverage down to 2^-27 (eliminating FP16 subnormal
//      underflow on flat/uniform 32k attention).
//    - Tracks L16 = sum_t fp16(p_t * 2^13) * 2^-13 alongside exact FP32 L so finalize_u computes
//      2 * sum_t p16_t * (v_t - 8) + sum_t p16_t = sum_t p16_t * (2*v_t - 15) without FP16-vs-FP32 bias cancellation error.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ void unpack_pair_spread(
    uint32_t pair, uint32_t &lo_h2, uint32_t &hi_h2) {
    const uint32_t c1032_bits = 0x64086408u; // half2(1032.0, 1032.0)
    uint32_t lo_bits = (pair & 0x000F000Fu) | 0x64006400u;
    uint32_t hi_bits = ((pair >> 4) & 0x000F000Fu) | 0x64006400u;
#ifdef PHASE2C_ABLATE_NO_SUB
    // timing-only: skip the -8 centering HSUB2s (wrong values)
    __half2 lo = *reinterpret_cast<const __half2*>(&lo_bits);
    __half2 hi = *reinterpret_cast<const __half2*>(&hi_bits);
    (void)c1032_bits;
#else
    __half2 c = *reinterpret_cast<const __half2*>(&c1032_bits);
    __half2 lo = __hsub2(*reinterpret_cast<const __half2*>(&lo_bits), c);
    __half2 hi = __hsub2(*reinterpret_cast<const __half2*>(&hi_bits), c);
#endif
    lo_h2 = *reinterpret_cast<const uint32_t*>(&lo);
    hi_h2 = *reinterpret_cast<const uint32_t*>(&hi);
}

__device__ __forceinline__ void unpack_u16(
    uint32_t raw16, uint32_t &lo_h2, uint32_t &hi_h2) {
    unpack_pair_spread(__byte_perm(raw16, 0u, 0x0100u), lo_h2, hi_h2);
}


#ifdef PHASE2C_ABLATE_NO_UNPACK_SCORE
#define UNPACK_SCORE(raw, lo, hi) do { (lo) = (raw); (hi) = (raw); } while (0)
#else
#define UNPACK_SCORE(raw, lo, hi) unpack_u16((raw), (lo), (hi))
#endif
#ifdef PHASE2C_ABLATE_NO_UNPACK_VALUE
#define UNPACK_VALUE(raw, lo, hi) do { (lo) = (raw); (hi) = (raw); } while (0)
#else
#define UNPACK_VALUE(raw, lo, hi) unpack_u16((raw), (lo), (hi))
#endif

template <int R2, int NUM_WARPS>
__host__ __device__ __forceinline__ constexpr size_t online_smem_bytes() {
    constexpr int BT = 32;
    constexpr int BH = 16;
    constexpr int ZP_STRIDE = R2 + 16;
    constexpr int RED_SLOTS = (R2 <= 768) ? (NUM_WARPS / 2) : 4;
    // sm_60 phase 2: single-stage Zp tile, Cos/Sin from global (see patch_sm60.py)
    return ((BT * ZP_STRIDE + 15) & ~size_t(15)) +
           2 * 64 * BH * sizeof(uint32_t) +
           RED_SLOTS * BT * 17 * sizeof(float) +
           (5 * BH + 16) * sizeof(float);
}

template <int R2, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 1)
void fused_online_kernel(
    const uint8_t* __restrict__ Zp,
    const __half* __restrict__ QT,
    const float* __restrict__ A,
    const float* __restrict__ Bs,
    const float* __restrict__ Cst,
    const float* __restrict__ CosT,
    const float* __restrict__ SinT,
    const float* __restrict__ CosB,
    const float* __restrict__ SinB,
    const float* __restrict__ Me,
    float* __restrict__ U,
    float* __restrict__ M_out,
    float* __restrict__ L_out,
    float* __restrict__ L16_out,
    int t_lo,
    int n_tok,
    int r2_stride,
    int64_t zp_b_stride,
    int g2,
    int s2,
    int H,
    int NS,
    int U_ns_stride
) {
    constexpr int BT = 32;
    constexpr int BH = 16;
    constexpr int KW = 64;
    constexpr int R = 2 * R2;
    constexpr int ZP_STRIDE = R2 + 16;
    constexpr int HALF_W = (R2 <= 768) ? (NUM_WARPS / 2) : 4;
    constexpr int RED_PHASES = NUM_WARPS / HALF_W;
    // phase 2b: probability scale 1024 (upstream 8192) so the half2 value
    // accumulator cannot overflow fp16: worst chunk sum is
    // 4 tokens * 1024 * 7.5 = 30720 < 65504. L16 tracks the actual
    // quantized p sum at this scale, as upstream. Declared numerics.
    constexpr float SCALE_UP = 1024.0f;
    constexpr float SCALE_DN = 1.0f / 1024.0f;

    const int hg = blockIdx.x;
    const int split = blockIdx.y;
    const int batch = blockIdx.z;
    const int h0 = hg * BH;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    // phase 2c lane maps: score sgid=lane>>1/stgp=lane&1; value lane=col pair.

    extern __shared__ uint8_t smem_raw[];
    // sm_60 phase 2: one Zp tile stage; CosT/SinT stay in global memory.
    uint8_t (*Zp_smem)[ZP_STRIDE] = reinterpret_cast<uint8_t (*)[ZP_STRIDE]>(smem_raw);
    size_t off = (BT * ZP_STRIDE + 15) & ~size_t(15);

    uint8_t* work_ab = smem_raw + off; off += 2 * 64 * BH * sizeof(uint32_t);
    uint32_t (*alpha_smem)[BH] = reinterpret_cast<uint32_t (*)[BH]>(work_ab);
    uint32_t (*beta_smem)[BH]  = reinterpret_cast<uint32_t (*)[BH]>(work_ab + 64 * BH * sizeof(uint32_t));
    __half (*Pt_smem)[BH]      = reinterpret_cast<__half (*)[BH]>(work_ab);  // [t][head], phase 2c
    // phase 2b: QT staging buffer (aliases alpha/beta/P; used only during
    // score, before alpha/beta are computed). [16 heads][192 vars + pad]
    __half (*QT_smem)[200]     = reinterpret_cast<__half (*)[200]>(work_ab);
    float* c0_smem             = reinterpret_cast<float*>(work_ab);
    float* s0_smem             = reinterpret_cast<float*>(work_ab + 64 * sizeof(float));

    float (*S_red)[BT][17] = reinterpret_cast<float (*)[BT][17]>(smem_raw + off); off += HALF_W * BT * 17 * sizeof(float);
    float* Cst_smem   = reinterpret_cast<float*>(smem_raw + off); off += BH * sizeof(float);
    float* m_smem     = reinterpret_cast<float*>(smem_raw + off); off += BH * sizeof(float);
    float* l_smem     = reinterpret_cast<float*>(smem_raw + off); off += BH * sizeof(float);
    float* l16_smem   = reinterpret_cast<float*>(smem_raw + off); off += BH * sizeof(float);
    float* scale_smem = reinterpret_cast<float*>(smem_raw + off); off += BH * sizeof(float);
    int* any_rescale  = reinterpret_cast<int*>(smem_raw + off);

    const uint8_t* Zp_b = Zp + (int64_t)batch * zp_b_stride;
    // phase 2b: QT is head-major [H, R] in this variant (fast path only).
    const __half* QT_b = QT + (int64_t)batch * H * R + (int64_t)h0 * R;
    const float* A_b = A + batch * 64 * H + h0;
    const float* B_b = Bs + batch * 64 * H + h0;
    const float* Cst_b = Cst + batch * H + h0;
    const float* Me_b = Me + batch * H + h0;

    if (tid < 64) {
        int q_lo_blk = t_lo >> 5;
        int r_lo_rem = t_lo & 31;
        float cb_q = CosB[q_lo_blk * 64 + tid], sb_q = SinB[q_lo_blk * 64 + tid];
        float ct_r = CosT[r_lo_rem * 64 + tid], st_r = SinT[r_lo_rem * 64 + tid];
        c0_smem[tid] = cb_q * ct_r - sb_q * st_r;
        s0_smem[tid] = sb_q * ct_r + cb_q * st_r;
    }
    if (tid < BH) {
        Cst_smem[tid] = Cst_b[tid];
        m_smem[tid] = Me_b[tid];
        l_smem[tid] = 0.0f;
        l16_smem[tid] = 0.0f;
    }
    __syncthreads();

    float a_reg[4], b_reg[4];
    if constexpr (NUM_WARPS <= 12) {
        if (tid < 256) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = tid + i * 256;
                int f = idx >> 4, h = idx & 15;
                float a = A_b[f * H + h], b = B_b[f * H + h];
                float c0 = c0_smem[f], s0 = s0_smem[f];
                a_reg[i] = a * c0 + b * s0;
                b_reg[i] = b * c0 - a * s0;
            }
        }
    }

    // phase 2c value layout: lane owns ALL 16 heads x 4 vars from byte
    // cols warp*64+lane*2, +1 (lo vars c,c+1; hi vars R2+c,R2+c+1).
    // One unpack_u16 per token instead of four (phase 2b: 4 heads x 16
    // vars). u_acc[head][lh][var] fp32 persistent across tiles.
    float u_acc[16][2][2];
    #pragma unroll
    for (int a = 0; a < 16; ++a)
        #pragma unroll
        for (int b = 0; b < 2; ++b)
            #pragma unroll
            for (int i = 0; i < 2; ++i) u_acc[a][b][i] = 0.0f;

    constexpr int CHUNKS_PER_ROW = R2 / 16;
    const int load_k0 = (tid % CHUNKS_PER_ROW) * 16;
    const int load_r0 = tid / CHUNKS_PER_ROW;
    int raw_col = (load_k0 < g2) ? load_k0 : (s2 + load_k0 - g2);
    const int load_col = (raw_col < r2_stride) ? raw_col : (raw_col - (r2_stride - g2));

    const int num_tiles = (n_tok > 0) ? ((n_tok + BT - 1) / BT) : 0;
    const int total_iters = (split < num_tiles) ? ((num_tiles - 1 - split) / NS + 1) : 0;

    auto issue_tile_load = [&](int stage, int tile_idx) {
        int tile_t0 = tile_idx * BT;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            int r = load_r0 + w * 8;
            int tok = tile_t0 + r;
            uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&Zp_smem[r][load_k0]));
            const uint8_t* gmem_addr = Zp_b + (int64_t)(t_lo + (tok < n_tok ? tok : 0)) * r2_stride + load_col;
            int src_sz = (tok < n_tok) ? 16 : 0;
            // sm_60: synchronous 16B copy instead of cp.async
            if (src_sz == 16) {
                *reinterpret_cast<uint4*>(&Zp_smem[r][load_k0]) =
                    *reinterpret_cast<const uint4*>(gmem_addr);
            } else {
                *reinterpret_cast<uint4*>(&Zp_smem[r][load_k0]) = make_uint4(0,0,0,0);
            }
            (void)smem_addr;
        }
        // sm_60: no cp.async groups
    };

    __syncthreads();  // sm_60 phase 2: single-stage, tile loads happen in-loop

    const int stage_head = tid / 24;   // QT staging: 384 threads = 16 heads x 24
    const int stage_sub = tid % 24;

    for (int iter = 0; iter < total_iters; ++iter) {
        const int tile_idx = split + iter * NS;
        const int tile_t0 = tile_idx * BT;

        // sm_60 phase 2: synchronous single-stage load, then barrier.
#ifndef PHASE2B_ABLATE_TILE_LOAD
        issue_tile_load(0, tile_idx);
#endif
        __syncthreads();

        float s_acc[2][8] = {{0.0f}};  // [row][head], phase 2c

        // phase 2c score GEMM, direct HFMA2. Lane outputs: rows
        // {sgid, sgid+16} x heads {stgp*8..+7} (16 outputs, as 2b's
        // 4x4, but half the Z unpacks: 2 rows instead of 4; QT smem
        // loads double, broadcast across lanes sharing stgp).
        // A pair-step covers 2 byte columns: lo nibbles -> QT[k],
        // hi nibbles -> QT[R2+k]. Half2 accumulation in chunks of
        // 4 pair-steps, then fp32 (same order per output as 2b).
        {
            const int sgid = lane >> 1;   // 0..15
            const int stgp = lane & 1;    // 0..1
            const int rows2[2] = {sgid, sgid + 16};
            __half2 acc[2][8];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = __float2half2_rn(0.0f);
            auto flush_acc = [&]() {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 v = __half22float2(acc[i][j]);
                        s_acc[i][j] += v.x + v.y;
                        acc[i][j] = __float2half2_rn(0.0f);
                    }
            };
#ifndef PHASE2B_ABLATE_SCORE
            if constexpr (R2 == 768) {
                // QT staging: ablation showed direct global QT loads cost
                // ~1.0 ms of 2.28 ms fused at 32K (sector waste: 4B used
                // per 32B sector, QT 48KB > L1). Stage QT cooperatively
                // in 8 chunks of 96 byte columns (coalesced, fully used)
                // into work_ab smem; warp w takes columns
                // chunk*96 + w*8 .. +7 in each chunk. Score reads smem.
                #pragma unroll
                for (int chunk = 0; chunk < 8; ++chunk) {
                    #pragma unroll
                    for (int rep = 0; rep < 4; ++rep) {
                        int kp = stage_sub + rep * 24;  // 0..95 half2 pairs
                        int k_global = (kp < 48) ? (chunk * 96 + kp * 2)
                                                 : (R2 + chunk * 96 + (kp - 48) * 2);
                        int k_smem = (kp < 48) ? (kp * 2) : (96 + (kp - 48) * 2);
#ifdef PHASE2B_ABLATE_QT_LOAD
                        *reinterpret_cast<__half2*>(&QT_smem[stage_head][k_smem]) =
                            __float2half2_rn(0.001f);
#else
                        *reinterpret_cast<__half2*>(&QT_smem[stage_head][k_smem]) =
                            *reinterpret_cast<const __half2*>(
                                QT_b + (int64_t)stage_head * R + k_global);
#endif
                    }
                    __syncthreads();
                    {
                        // 4 pair-steps of this warp in the chunk: cache
                        // zlo/zhi in registers, then per head one float4
                        // QT load (8 vars = 4 pair-steps) lo and hi.
                        const int c_rel0 = warp_id * 8;
                        const int c0 = chunk * 96 + c_rel0;
                        __half2 zlo_s[2][4], zhi_s[2][4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            #pragma unroll
                            for (int pr = 0; pr < 2; ++pr) {
                                uint32_t w = *reinterpret_cast<const uint32_t*>(
                                    &Zp_smem[rows2[i]][c0 + pr * 4]);
                                uint32_t lo, hi;
                                UNPACK_SCORE((uint16_t)w, lo, hi);
                                zlo_s[i][pr * 2] = *reinterpret_cast<__half2*>(&lo);
                                zhi_s[i][pr * 2] = *reinterpret_cast<__half2*>(&hi);
                                UNPACK_SCORE((uint16_t)(w >> 16), lo, hi);
                                zlo_s[i][pr * 2 + 1] = *reinterpret_cast<__half2*>(&lo);
                                zhi_s[i][pr * 2 + 1] = *reinterpret_cast<__half2*>(&hi);
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float4 qlo4 = *reinterpret_cast<const float4*>(
                                &QT_smem[stgp * 8 + j][c_rel0]);
                            float4 qhi4 = *reinterpret_cast<const float4*>(
                                &QT_smem[stgp * 8 + j][96 + c_rel0]);
                            __half2 qlo[4] = {
                                *reinterpret_cast<__half2*>(&qlo4.x),
                                *reinterpret_cast<__half2*>(&qlo4.y),
                                *reinterpret_cast<__half2*>(&qlo4.z),
                                *reinterpret_cast<__half2*>(&qlo4.w)};
                            __half2 qhi[4] = {
                                *reinterpret_cast<__half2*>(&qhi4.x),
                                *reinterpret_cast<__half2*>(&qhi4.y),
                                *reinterpret_cast<__half2*>(&qhi4.z),
                                *reinterpret_cast<__half2*>(&qhi4.w)};
                            #pragma unroll
                            for (int step = 0; step < 4; ++step)
                                #pragma unroll
                                for (int i = 0; i < 2; ++i) {
                                    acc[i][j] = __hfma2(zlo_s[i][step], qlo[step], acc[i][j]);
                                    acc[i][j] = __hfma2(zhi_s[i][step], qhi[step], acc[i][j]);
                                }
                        }
                    }
                    flush_acc();
                    __syncthreads();  // before next chunk / alpha overwrite
                }
            } else {
                // Generic R2 (not the fast-path geometry): direct QT loads.
                #pragma unroll
                for (int step = 0; step < KW / 2; ++step) {
                    int c = warp_id * KW + step * 2;
                    __half2 zlo[2], zhi[2];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        uint32_t lo, hi;
                        UNPACK_SCORE(*reinterpret_cast<const uint16_t*>(
                                       &Zp_smem[rows2[i]][c]), lo, hi);
                        zlo[i] = *reinterpret_cast<__half2*>(&lo);
                        zhi[i] = *reinterpret_cast<__half2*>(&hi);
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const __half* qt_h = QT_b + (int64_t)(stgp * 8 + j) * R;
                        __half2 qlo = *reinterpret_cast<const __half2*>(qt_h + c);
                        __half2 qhi = *reinterpret_cast<const __half2*>(qt_h + R2 + c);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            acc[i][j] = __hfma2(zlo[i], qlo, acc[i][j]);
                            acc[i][j] = __hfma2(zhi[i], qhi, acc[i][j]);
                        }
                    }
                    if ((step & 3) == 3) flush_acc();
                }
            }
#endif
            // KW/2 = 32 steps, multiple of 4: acc already flushed.

            // alpha/beta computed after score: work_ab held QT staging
            // during score and is reused here (barrier at chunk end).
        if constexpr (NUM_WARPS <= 12) {
            if (tid < 256) {
                const float* cb_ptr = CosB + tile_idx * 64;
                const float* sb_ptr = SinB + tile_idx * 64;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int idx = tid + i * 256;
                    int f = idx >> 4, h = idx & 15;
                    float cb = __ldg(&cb_ptr[f]), sb = __ldg(&sb_ptr[f]);
                    alpha_smem[f][h] = __float_as_uint(a_reg[i] * cb + b_reg[i] * sb);
                    beta_smem[f][h]  = __float_as_uint(b_reg[i] * cb - a_reg[i] * sb);
                }
            }
        } else {
            int q_blk = t_lo >> 5, r_rem = t_lo & 31;
            const float* cb_ptr = CosB + tile_idx * 64;
            const float* sb_ptr = SinB + tile_idx * 64;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int idx = tid + i * 512;
                int f = idx >> 4, h = idx & 15;
                float cb_q = __ldg(&CosB[q_blk * 64 + f]), sb_q = __ldg(&SinB[q_blk * 64 + f]);
                float ct_r = __ldg(&CosT[r_rem * 64 + f]), st_r = __ldg(&SinT[r_rem * 64 + f]);
                float c0 = cb_q * ct_r - sb_q * st_r;
                float s0 = sb_q * ct_r + cb_q * st_r;
                float a = __ldg(&A_b[f * H + h]), b = __ldg(&B_b[f * H + h]);
                float ar = a * c0 + b * s0, br = b * c0 - a * s0;
                float cb = __ldg(&cb_ptr[f]), sb = __ldg(&sb_ptr[f]);
                alpha_smem[f][h] = __float_as_uint(ar * cb + br * sb);
                beta_smem[f][h]  = __float_as_uint(br * cb - ar * sb);
            }
        }
        if (tid == 0) *any_rescale = 0;
        __syncthreads();

            // RoPE partial: this warp sums frequencies
            // [warp_id*64/NUM_WARPS, ...) into its s_acc outputs; the
            // cross-warp S_red reduction completes the sum. fp32.
            // NUM_WARPS=12 -> slices of 6,6,5,5,... via integer bounds.
            {
                int f_lo = (warp_id * 64) / NUM_WARPS;
                int f_hi = ((warp_id + 1) * 64) / NUM_WARPS;
                for (int f = f_lo; f < f_hi; ++f) {
                    float al[8], be[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        al[j] = __uint_as_float(alpha_smem[f][stgp * 8 + j]);
                        be[j] = __uint_as_float(beta_smem[f][stgp * 8 + j]);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float ct = CosT[rows2[i] * 64 + f];
                        float st = SinT[rows2[i] * 64 + f];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            s_acc[i][j] += ct * al[j] + st * be[j];
                    }
                }
            }
            // Constant term once (warp 0), as in the phase-2 kernel.
            if (warp_id == 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float cst = Cst_smem[stgp * 8 + j];
                    s_acc[0][j] += cst;
                    s_acc[1][j] += cst;
                }
            }
        }

        {
            const int sgid = lane >> 1, stgp = lane & 1;
            if (warp_id < HALF_W) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    S_red[warp_id][sgid][stgp * 8 + j]      = s_acc[0][j];
                    S_red[warp_id][sgid + 16][stgp * 8 + j] = s_acc[1][j];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int ph = 1; ph < RED_PHASES; ++ph) {
                if (warp_id >= ph * HALF_W && warp_id < (ph + 1) * HALF_W) {
                    int wd = warp_id - ph * HALF_W;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        S_red[wd][sgid][stgp * 8 + j]      += s_acc[0][j];
                        S_red[wd][sgid + 16][stgp * 8 + j] += s_acc[1][j];
                    }
                }
                __syncthreads();
            }
        }

        const bool tok_valid = (tile_t0 + lane < n_tok);
        for (int h = warp_id; h < BH; h += NUM_WARPS) {
            float s_val = -INFINITY;
            if (tok_valid) {
                s_val = 0.0f;
                #pragma unroll
                for (int w = 0; w < HALF_W; ++w) {
                    s_val += S_red[w][lane][h];
                }
            }
            float tmax = s_val;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, mask));
            }
            float m_old = m_smem[h];
            float m_new = fmaxf(m_old, tmax);
            float sc = (m_new == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
            float p_val = (m_new == -INFINITY) ? 0.0f : exp2f(s_val - m_new);
            __half p_h = __float2half(p_val * SCALE_UP);
            float p16_val = __half2float(p_h) * SCALE_DN;

            float p_sum = p_val;
            float p16_sum = p16_val;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                p_sum   += __shfl_xor_sync(0xffffffffu, p_sum, mask);
                p16_sum += __shfl_xor_sync(0xffffffffu, p16_sum, mask);
            }
            Pt_smem[lane][h] = p_h;
            if (lane == 0) {
                m_smem[h] = m_new;
                l_smem[h] = l_smem[h] * sc + p_sum;
                l16_smem[h] = l16_smem[h] * sc + p16_sum;
                scale_smem[h] = sc;
                if (sc != 1.0f) *any_rescale = 1;
            }
        }
        __syncthreads();

        if (*any_rescale) {
            #pragma unroll
            for (int head = 0; head < 16; ++head) {
                float sc = scale_smem[head];
                #pragma unroll
                for (int lh = 0; lh < 2; ++lh)
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) u_acc[head][lh][i] *= sc;
            }
        }

        // phase 2c value GEMM, direct HFMA2. Lane owns all 16 heads x
        // 4 vars (see u_acc layout): ONE unpack_u16 per token (phase 2b
        // did four for 4 heads x 16 vars), same HFMA2 count. vacc is
        // over HEAD PAIRS: half2 components are heads (2hp, 2hp+1) for
        // one var v in {lo c, lo c+1, hi c, hi c+1}, so P loads are
        // 8 LDS.32/token from Pt_smem[t][head] (broadcast across lanes)
        // and the z scalar is duplicated into both components.
        // Converted into fp32 u_acc every 4 tokens (scale 1024 + L16).
        {
            __half2 vacc[8][4];
            #pragma unroll
            for (int a = 0; a < 8; ++a)
                #pragma unroll
                for (int b = 0; b < 4; ++b)
                    vacc[a][b] = __float2half2_rn(0.0f);
            auto flush_vacc = [&]() {
                #pragma unroll
                for (int hp = 0; hp < 8; ++hp)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        float2 f = __half22float2(vacc[hp][v]);
                        u_acc[2 * hp][v >> 1][v & 1] += f.x;
                        u_acc[2 * hp + 1][v >> 1][v & 1] += f.y;
                        vacc[hp][v] = __float2half2_rn(0.0f);
                    }
            };
#ifndef PHASE2B_ABLATE_VALUE
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                __half2 pp[8];
                #pragma unroll
                for (int hp = 0; hp < 8; ++hp)
                    pp[hp] = *reinterpret_cast<const __half2*>(&Pt_smem[t][2 * hp]);
                uint32_t lo, hi;
                UNPACK_VALUE(*reinterpret_cast<const uint16_t*>(
                                 &Zp_smem[t][warp_id * KW + lane * 2]), lo, hi);
                __half2 zlo = *reinterpret_cast<__half2*>(&lo);
                __half2 zhi = *reinterpret_cast<__half2*>(&hi);
                __half2 zdup[4] = {
                    __halves2half2(__low2half(zlo), __low2half(zlo)),
                    __halves2half2(__high2half(zlo), __high2half(zlo)),
                    __halves2half2(__low2half(zhi), __low2half(zhi)),
                    __halves2half2(__high2half(zhi), __high2half(zhi))};
                #pragma unroll
                for (int hp = 0; hp < 8; ++hp)
                    #pragma unroll
                    for (int v = 0; v < 4; ++v)
                        vacc[hp][v] = __hfma2(pp[hp], zdup[v], vacc[hp][v]);
                if ((t & 3) == 3) flush_vacc();
            }
#endif
        }

        __syncthreads();  // sm_60 phase 2: all reads done before next tile overwrites Zp_smem
    }

    const int64_t split_idx = ((int64_t)batch * U_ns_stride + split) * H + h0;
    if (tid < BH) {
        M_out[split_idx + tid]   = m_smem[tid];
        L_out[split_idx + tid]   = l_smem[tid];
        L16_out[split_idx + tid] = l16_smem[tid];
    }
    float* U_base = U + split_idx * R;
    {
        const int c_base = warp_id * KW + lane * 2;
        #pragma unroll
        for (int head = 0; head < 16; ++head) {
            *reinterpret_cast<float2*>(U_base + head * R + c_base) = make_float2(
                u_acc[head][0][0] * SCALE_DN, u_acc[head][0][1] * SCALE_DN);
            *reinterpret_cast<float2*>(U_base + head * R + R2 + c_base) =
                make_float2(u_acc[head][1][0] * SCALE_DN,
                            u_acc[head][1][1] * SCALE_DN);
        }
    }
}

__global__ void finalize_u_kernel(
    const float* __restrict__ U,
    const float* __restrict__ M_in,
    const float* __restrict__ L16_in,
    const float* __restrict__ Mt,
    const float* __restrict__ InvLt,
    __half* __restrict__ Out_hkv,
    int Bsz, int NS, int U_ns_stride, int Hq, int Hkv, int R
) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int g = Hq / Hkv;
    const int hkv = h / g;
    const int gh = h % g;

    const float mt = Mt[b * Hq + h];
    const float inv_lt = InvLt[b * Hq + h];
    const float safe_mt = isinf(mt) ? 0.0f : mt;

    float u_sum = 0.0f;
    float l16_sum = 0.0f;
    for (int s = 0; s < NS; ++s) {
        int64_t idx = ((int64_t)b * U_ns_stride + s) * Hq + h;
        float ms = M_in[idx];
        float w = isinf(ms) ? 0.0f : exp2f(ms - safe_mt);
        u_sum += U[idx * R + col] * w;
        l16_sum += L16_in[idx] * w;
    }
    float u_norm = (2.0f * u_sum + l16_sum) * inv_lt;
    int64_t out_row = (int64_t)hkv * (Bsz * g) + b * g + gh;
    Out_hkv[out_row * R + col] = __float2half(u_norm);
}


// ---------------------------------------------------------------------------
// Phase 2b fast-path aux kernels (replace ~40 small torch ops per layer).
// Geometry fixed to the Qwen3-4B codec contract: Hq=32, Hkv=8, g=4, d=128,
// r=1536, B=1. Wrapper asserts these; upstream Decoder path stays fallback.
// ---------------------------------------------------------------------------

// prep: A/B/cst/qs from q + qh (qh = WK bmm output, already 2*qh in
// [H, R] layout = QT). mu_heads [32,128] fp32, cK [8,128] fp32 cached
// per layer by the wrapper. cst = sum_d q*cK + 0.5*sum_r qh (qh carries
// the factor 2 that upstream applied after the bmm).
__global__ void prep_abcs_kernel(
    const __half* __restrict__ q, const __half* __restrict__ qh,
    const float* __restrict__ mu, const float* __restrict__ cK,
    float* __restrict__ A, float* __restrict__ B,
    float* __restrict__ cst, float* __restrict__ qs,
    float scale, int R
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 128 threads
    __shared__ float qs_s[128];
    __shared__ float red[32];
    float qf = __half2float(q[h * 128 + d]);
    float qsv = qf * scale;
    qs_s[d] = qsv;
    qs[h * 128 + d] = qsv;
    __syncthreads();
    if (d < 64) {
        const float* mu_h = mu + h * 128;
        A[d * 32 + h] = qs_s[d] * mu_h[d] + qs_s[d + 64] * mu_h[d + 64];
        B[d * 32 + h] = qs_s[d + 64] * mu_h[d] - qs_s[d] * mu_h[d + 64];
    }
    float part = qf * cK[(h >> 2) * 128 + d];
    const __half* qh_h = qh + (int64_t)h * R;
    float qh_sum = 0.0f;
    for (int r = d; r < R; r += 128) qh_sum += __half2float(qh_h[r]);
    part += 0.5f * qh_sum;
    // block reduce sum (128 threads)
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, mask);
    if ((d & 31) == 0) red[d >> 5] = part;
    __syncthreads();
    if (d == 0) cst[h] = red[0] + red[1] + red[2] + red[3];
}

// exact sinks/window: me/le/oe for n <= 256 exact tokens, fp32 internal
// (same math as upstream __call__ exact part; summation order differs).
__global__ void exact_window_kernel(
    const float* __restrict__ qs, const __half* __restrict__ kx,
    const __half* __restrict__ vx, float* __restrict__ me,
    float* __restrict__ le, float* __restrict__ oe, int n
) {
    const int h = blockIdx.x;
    const int hkv = h >> 2;
    const int tid = threadIdx.x;  // 128 threads
    __shared__ float qs_s[128];
    __shared__ float pe[256];
    __shared__ float red[32];
    qs_s[tid] = qs[h * 128 + tid];
    __syncthreads();
    float my_max = -INFINITY;
    for (int t = tid; t < n; t += 128) {
        const __half* krow = kx + ((int64_t)hkv * n + t) * 128;
        float s = 0.0f;
        #pragma unroll
        for (int d = 0; d < 128; ++d) s += qs_s[d] * __half2float(krow[d]);
        pe[t] = s;
        my_max = fmaxf(my_max, s);
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, mask));
    if ((tid & 31) == 0) red[tid >> 5] = my_max;
    __syncthreads();
    float m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();  // red reuse below
    float my_sum = 0.0f;
    for (int t = tid; t < n; t += 128) {
        float p = exp2f(pe[t] - m);
        pe[t] = p;
        my_sum += p;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        my_sum += __shfl_xor_sync(0xffffffffu, my_sum, mask);
    if ((tid & 31) == 0) red[tid >> 5] = my_sum;
    __syncthreads();
    if (tid == 0) {
        me[h] = m;
        le[h] = red[0] + red[1] + red[2] + red[3];
    }
    float acc = 0.0f;
    for (int t = 0; t < n; ++t)
        acc += pe[t] * __half2float(vx[((int64_t)hkv * n + t) * 128 + tid]);
    oe[h * 128 + tid] = acc;
}

// select_blocks SKIP=False, B=1: same math as _SelectBlocksTorch.
__global__ void select_blocks_kernel(
    const float* __restrict__ M, const float* __restrict__ Lsum,
    const float* __restrict__ me, const float* __restrict__ le,
    float* __restrict__ Mt, float* __restrict__ InvLt,
    float* __restrict__ Lcoded, float* __restrict__ Lkept,
    float* __restrict__ coded_mass, int splits
) {
    const int h = threadIdx.x;  // 32 heads
    float mc = -INFINITY;
    for (int s = 0; s < splits; ++s) mc = fmaxf(mc, M[s * 32 + h]);
    float mt = fmaxf(mc, me[h]);
    float safe_mt = isinf(mt) ? 0.0f : mt;
    float lc = 0.0f;
    for (int s = 0; s < splits; ++s)
        lc += Lsum[s * 32 + h] * exp2f(M[s * 32 + h] - safe_mt);
    float lt = lc + le[h] * exp2f(me[h] - safe_mt);
    float inv_lt = (lt > 0.0f) ? 1.0f / lt : 0.0f;
    Mt[h] = mt;
    InvLt[h] = inv_lt;
    Lcoded[h] = lc;
    Lkept[h] = lc;
    coded_mass[h] = lc * inv_lt;
}

// epilogue: out = oc*sV + coded_mass*cV + oe * exp2(me-mt) * inv_lt.
__global__ void epilogue_kernel(
    const __half* __restrict__ oc, const float* __restrict__ oe,
    const float* __restrict__ me, const float* __restrict__ Mt,
    const float* __restrict__ InvLt, const float* __restrict__ coded_mass,
    const float* __restrict__ sV, const float* __restrict__ cV,
    float* __restrict__ out
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;  // 128
    float w_exact = exp2f(me[h] - Mt[h]) * InvLt[h];
    out[h * 128 + d] = __half2float(oc[h * 128 + d]) * sV[h >> 2]
                     + coded_mass[h] * cV[h * 128 + d]
                     + oe[h * 128 + d] * w_exact;
}

template <int R2, int NW>
static int dispatch_impl(
    const void* Zp, const void* QT, const void* A, const void* Bs,
    const void* Cst, const void* CosT, const void* SinT,
    const void* CosB, const void* SinB,
    const void* Me, void* U, void* M_out, void* L_out, void* L16_out,
    int Bsz, int H, int t_lo, int n_tok, int r2_stride, int64_t zp_b_stride,
    int g2, int s2, int NS, int U_ns_stride, cudaStream_t stream
) {
    constexpr size_t smem = online_smem_bytes<R2, NW>();
    if (smem > 49152) return -3;  // sm_60: 48 KiB dynamic smem/block cap (R2=1024 does not fit)
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t err = cudaFuncSetAttribute(
            fused_online_kernel<R2, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (err != cudaSuccess) return static_cast<int>(err);
        attr_set = true;
    }
    dim3 grid(H / 16, NS, Bsz);
    dim3 block(NW * 32);
    fused_online_kernel<R2, NW><<<grid, block, smem, stream>>>(
        static_cast<const uint8_t*>(Zp),
        static_cast<const __half*>(QT),
        static_cast<const float*>(A),
        static_cast<const float*>(Bs),
        static_cast<const float*>(Cst),
        static_cast<const float*>(CosT),
        static_cast<const float*>(SinT),
        static_cast<const float*>(CosB),
        static_cast<const float*>(SinB),
        static_cast<const float*>(Me),
        static_cast<float*>(U),
        static_cast<float*>(M_out),
        static_cast<float*>(L_out),
        static_cast<float*>(L16_out),
        t_lo, n_tok, r2_stride, zp_b_stride, g2, s2, H, NS, U_ns_stride
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" {

int launch_fused_online(
    int R2,
    const void* Zp, const void* QT, const void* A, const void* Bs,
    const void* Cst, const void* CosT, const void* SinT,
    const void* CosB, const void* SinB,
    const void* Me, void* U, void* M_out, void* L_out, void* L16_out,
    int Bsz, int H, int t_lo, int n_tok, int r2_stride, int64_t zp_b_stride,
    int g2, int s2, int NS, int U_ns_stride, cudaStream_t stream
) {
    if ((r2_stride & 15) != 0 || (g2 & 15) != 0 || (s2 & 15) != 0 || (H & 15) != 0) {
        return -2;
    }
    if (R2 == 512) {
        return dispatch_impl<512, 8>(Zp, QT, A, Bs, Cst, CosT, SinT, CosB, SinB, Me, U, M_out, L_out, L16_out,
                                     Bsz, H, t_lo, n_tok, r2_stride, zp_b_stride, g2, s2, NS, U_ns_stride, stream);
    }
    if (R2 == 768) {
        return dispatch_impl<768, 12>(Zp, QT, A, Bs, Cst, CosT, SinT, CosB, SinB, Me, U, M_out, L_out, L16_out,
                                      Bsz, H, t_lo, n_tok, r2_stride, zp_b_stride, g2, s2, NS, U_ns_stride, stream);
    }
    if (R2 == 1024) {
        return dispatch_impl<1024, 16>(Zp, QT, A, Bs, Cst, CosT, SinT, CosB, SinB, Me, U, M_out, L_out, L16_out,
                                       Bsz, H, t_lo, n_tok, r2_stride, zp_b_stride, g2, s2, NS, U_ns_stride, stream);
    }
    return -1;
}

int launch_finalize_u(
    const void* U, const void* M_in, const void* L16_in,
    const void* Mt, const void* InvLt, void* Out_hkv,
    int Bsz, int NS, int U_ns_stride, int Hq, int Hkv, int R, cudaStream_t stream
) {
    dim3 grid(R / 128, Hq, Bsz);
    dim3 block(128);
    finalize_u_kernel<<<grid, block, 0, stream>>>(
        static_cast<const float*>(U),
        static_cast<const float*>(M_in),
        static_cast<const float*>(L16_in),
        static_cast<const float*>(Mt),
        static_cast<const float*>(InvLt),
        static_cast<__half*>(Out_hkv),
        Bsz, NS, U_ns_stride, Hq, Hkv, R
    );
    return static_cast<int>(cudaGetLastError());
}


int launch_prep_abcs(
    const void* q, const void* qh, const void* mu, const void* cK,
    void* A, void* B, void* cst, void* qs, float scale, int R,
    cudaStream_t stream
) {
    prep_abcs_kernel<<<32, 128, 0, stream>>>(
        static_cast<const __half*>(q), static_cast<const __half*>(qh),
        static_cast<const float*>(mu), static_cast<const float*>(cK),
        static_cast<float*>(A), static_cast<float*>(B),
        static_cast<float*>(cst), static_cast<float*>(qs), scale, R);
    return static_cast<int>(cudaGetLastError());
}

int launch_exact_window(
    const void* qs, const void* kx, const void* vx, void* me, void* le,
    void* oe, int n, cudaStream_t stream
) {
    if (n > 256) return -4;
    exact_window_kernel<<<32, 128, 0, stream>>>(
        static_cast<const float*>(qs), static_cast<const __half*>(kx),
        static_cast<const __half*>(vx), static_cast<float*>(me),
        static_cast<float*>(le), static_cast<float*>(oe), n);
    return static_cast<int>(cudaGetLastError());
}

int launch_select_blocks(
    const void* M, const void* Lsum, const void* me, const void* le,
    void* Mt, void* InvLt, void* Lcoded, void* Lkept, void* coded_mass,
    int splits, cudaStream_t stream
) {
    select_blocks_kernel<<<1, 32, 0, stream>>>(
        static_cast<const float*>(M), static_cast<const float*>(Lsum),
        static_cast<const float*>(me), static_cast<const float*>(le),
        static_cast<float*>(Mt), static_cast<float*>(InvLt),
        static_cast<float*>(Lcoded), static_cast<float*>(Lkept),
        static_cast<float*>(coded_mass), splits);
    return static_cast<int>(cudaGetLastError());
}

int launch_epilogue(
    const void* oc, const void* oe, const void* me, const void* Mt,
    const void* InvLt, const void* coded_mass, const void* sV,
    const void* cV, void* out, cudaStream_t stream
) {
    epilogue_kernel<<<32, 128, 0, stream>>>(
        static_cast<const __half*>(oc), static_cast<const float*>(oe),
        static_cast<const float*>(me), static_cast<const float*>(Mt),
        static_cast<const float*>(InvLt), static_cast<const float*>(coded_mass),
        static_cast<const float*>(sV), static_cast<const float*>(cV),
        static_cast<float*>(out));
    return static_cast<int>(cudaGetLastError());
}

}
