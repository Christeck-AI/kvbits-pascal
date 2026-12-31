// Cooperative head-tiled single-pass fused online softmax decode kernel for KVBits (SM80+ / SM89 L4).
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

// Pascal (sm_60): emulate mma m16n8k16 f16 with shuffles + FMA.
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

// Pascal (sm_60) replacement: emulate mma.sync m16n8k8 tf32 with shuffles + FMA.
// Fragment layout (PTX): A a0(row=gid,k=tgp) a1(row=gid+8,k=tgp) a2(row=gid,k=tgp+4) a3(row=gid+8,k=tgp+4);
// B b0(k=tgp,col=gid) b1(k=tgp+4,col=gid); C c0(row=gid,col=tgp*2) c1(col+1) c2(row=gid+8) c3(row+8,col+1).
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
        // A[row][k] for row=gid and gid+8: owner lane = (row%8)*4 + (k%4)
        int src_a = gid * 4 + (k & 3);
        float a_top = __shfl_sync(0xffffffffu, (k < 4) ? af[0] : af[2], src_a);
        float a_bot = __shfl_sync(0xffffffffu, (k < 4) ? af[1] : af[3], src_a);
        // B[k][col] for col=tgp*2 and tgp*2+1: owner lane = col*4 + (k%4)
        float b0 = __shfl_sync(0xffffffffu, (k < 4) ? bf[0] : bf[1], (tgp * 2) * 4 + (k & 3));
        float b1 = __shfl_sync(0xffffffffu, (k < 4) ? bf[0] : bf[1], (tgp * 2 + 1) * 4 + (k & 3));
        d[0] = fmaf(a_top, b0, d[0]);
        d[1] = fmaf(a_top, b1, d[1]);
        d[2] = fmaf(a_bot, b0, d[2]);
        d[3] = fmaf(a_bot, b1, d[3]);
    }
}

__device__ __forceinline__ uint32_t to_tf32(float x) {
    return __float_as_uint(x);  // sm_60: no tf32; keep full fp32 (more precise)
}

__device__ __forceinline__ void unpack_pair_spread(
    uint32_t pair, uint32_t &lo_h2, uint32_t &hi_h2) {
    const uint32_t c1032_bits = 0x64086408u; // half2(1032.0, 1032.0)
    uint32_t lo_bits = (pair & 0x000F000Fu) | 0x64006400u;
    uint32_t hi_bits = ((pair >> 4) & 0x000F000Fu) | 0x64006400u;
    __half2 c = *reinterpret_cast<const __half2*>(&c1032_bits);
    __half2 lo = __hsub2(*reinterpret_cast<const __half2*>(&lo_bits), c);
    __half2 hi = __hsub2(*reinterpret_cast<const __half2*>(&hi_bits), c);
    lo_h2 = *reinterpret_cast<const uint32_t*>(&lo);
    hi_h2 = *reinterpret_cast<const uint32_t*>(&hi);
}

__device__ __forceinline__ void unpack_u16(
    uint32_t raw16, uint32_t &lo_h2, uint32_t &hi_h2) {
    unpack_pair_spread(__byte_perm(raw16, 0u, 0x0100u), lo_h2, hi_h2);
}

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
    constexpr float SCALE_UP = 8192.0f;
    constexpr float SCALE_DN = 1.0f / 8192.0f;

    const int hg = blockIdx.x;
    const int split = blockIdx.y;
    const int batch = blockIdx.z;
    const int h0 = hg * BH;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tgp = lane & 3;   // 0..3

    extern __shared__ uint8_t smem_raw[];
    // sm_60 phase 2: one Zp tile stage; CosT/SinT stay in global memory.
    uint8_t (*Zp_smem)[ZP_STRIDE] = reinterpret_cast<uint8_t (*)[ZP_STRIDE]>(smem_raw);
    size_t off = (BT * ZP_STRIDE + 15) & ~size_t(15);

    uint8_t* work_ab = smem_raw + off; off += 2 * 64 * BH * sizeof(uint32_t);
    uint32_t (*alpha_smem)[BH] = reinterpret_cast<uint32_t (*)[BH]>(work_ab);
    uint32_t (*beta_smem)[BH]  = reinterpret_cast<uint32_t (*)[BH]>(work_ab + 64 * BH * sizeof(uint32_t));
    __half (*P_smem)[BT + 8]   = reinterpret_cast<__half (*)[BT + 8]>(work_ab);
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
    const __half* QT_b = QT + (int64_t)batch * R * H + h0;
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

    uint32_t q_lo[4][2][2];
    uint32_t q_hi[4][2][2];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int k_base = warp_id * KW + kt * 16;
        int k0 = k_base + tgp * 2;
        int k1 = k0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int h_col = nt * 8 + gid;
            __half2 h2_lo0 = __halves2half2(QT_b[(k0 + 0) * H + h_col], QT_b[(k0 + 1) * H + h_col]);
            __half2 h2_lo1 = __halves2half2(QT_b[(k1 + 0) * H + h_col], QT_b[(k1 + 1) * H + h_col]);
            __half2 h2_hi0 = __halves2half2(QT_b[(R2 + k0 + 0) * H + h_col], QT_b[(R2 + k0 + 1) * H + h_col]);
            __half2 h2_hi1 = __halves2half2(QT_b[(R2 + k1 + 0) * H + h_col], QT_b[(R2 + k1 + 1) * H + h_col]);
            q_lo[kt][nt][0] = *reinterpret_cast<uint32_t*>(&h2_lo0);
            q_lo[kt][nt][1] = *reinterpret_cast<uint32_t*>(&h2_lo1);
            q_hi[kt][nt][0] = *reinterpret_cast<uint32_t*>(&h2_hi0);
            q_hi[kt][nt][1] = *reinterpret_cast<uint32_t*>(&h2_hi1);
        }
    }

    float u_lo[8][4];
    float u_hi[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u_lo[nt][i] = 0.0f;
            u_hi[nt][i] = 0.0f;
        }
    }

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

    const float cst_c0_n0 = Cst_smem[tgp * 2],     cst_c1_n0 = Cst_smem[tgp * 2 + 1];
    const float cst_c0_n1 = Cst_smem[8 + tgp * 2], cst_c1_n1 = Cst_smem[8 + tgp * 2 + 1];

    for (int iter = 0; iter < total_iters; ++iter) {
        const int tile_idx = split + iter * NS;
        const int tile_t0 = tile_idx * BT;

        // sm_60 phase 2: synchronous single-stage load, then barrier.
        issue_tile_load(0, tile_idx);
        __syncthreads();

        if constexpr (NUM_WARPS <= 12) {
            if (tid < 256) {
                const float* cb_ptr = CosB + tile_idx * 64;
                const float* sb_ptr = SinB + tile_idx * 64;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int idx = tid + i * 256;
                    int f = idx >> 4, h = idx & 15;
                    float cb = __ldg(&cb_ptr[f]), sb = __ldg(&sb_ptr[f]);
                    alpha_smem[f][h] = to_tf32(a_reg[i] * cb + b_reg[i] * sb);
                    beta_smem[f][h]  = to_tf32(b_reg[i] * cb - a_reg[i] * sb);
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
                alpha_smem[f][h] = to_tf32(ar * cb + br * sb);
                beta_smem[f][h]  = to_tf32(br * cb - ar * sb);
            }
        }
        if (tid == 0) *any_rescale = 0;
        __syncthreads();

        float s_acc[2][2][4] = {{{0.0f}}};
        float rope_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (warp_id < 4) {
            int mt = warp_id >> 1;
            int nt = warp_id & 1;
            float c0v = nt ? cst_c0_n1 : cst_c0_n0;
            float c1v = nt ? cst_c1_n1 : cst_c1_n0;
            rope_q[0] = c0v; rope_q[1] = c1v;
            rope_q[2] = c0v; rope_q[3] = c1v;
            int r0 = mt * 16 + gid, r1 = r0 + 8;
            int h_col = nt * 8 + gid;
            #pragma unroll
            for (int kf = 0; kf < 64; kf += 8) {
                int f0 = kf + tgp, f1 = f0 + 4;
                uint32_t ca[4] = {to_tf32(CosT[r0 * 64 + f0]), to_tf32(CosT[r1 * 64 + f0]), to_tf32(CosT[r0 * 64 + f1]), to_tf32(CosT[r1 * 64 + f1])};
                uint32_t cb[2] = {alpha_smem[f0][h_col], alpha_smem[f1][h_col]};
                mma_tf32_m16n8k8(rope_q, ca, cb);
                uint32_t sa[4] = {to_tf32(SinT[r0 * 64 + f0]), to_tf32(SinT[r1 * 64 + f0]), to_tf32(SinT[r0 * 64 + f1]), to_tf32(SinT[r1 * 64 + f1])};
                uint32_t sb[2] = {beta_smem[f0][h_col], beta_smem[f1][h_col]};
                mma_tf32_m16n8k8(rope_q, sa, sb);
            }
            if (warp_id == 0) { s_acc[0][0][0] = rope_q[0]; s_acc[0][0][1] = rope_q[1]; s_acc[0][0][2] = rope_q[2]; s_acc[0][0][3] = rope_q[3]; }
            if (warp_id == 1) { s_acc[0][1][0] = rope_q[0]; s_acc[0][1][1] = rope_q[1]; s_acc[0][1][2] = rope_q[2]; s_acc[0][1][3] = rope_q[3]; }
            if (warp_id == 2) { s_acc[1][0][0] = rope_q[0]; s_acc[1][0][1] = rope_q[1]; s_acc[1][0][2] = rope_q[2]; s_acc[1][0][3] = rope_q[3]; }
            if (warp_id == 3) { s_acc[1][1][0] = rope_q[0]; s_acc[1][1][1] = rope_q[1]; s_acc[1][1][2] = rope_q[2]; s_acc[1][1][3] = rope_q[3]; }
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int c0 = warp_id * KW + kt * 16 + tgp * 2;
            int c1 = c0 + 8;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = mt * 16 + gid, r1 = r0 + 8;
                uint32_t a_lo[4], a_hi[4];
                unpack_u16(*reinterpret_cast<const uint16_t*>(&Zp_smem[r0][c0]), a_lo[0], a_hi[0]);
                unpack_u16(*reinterpret_cast<const uint16_t*>(&Zp_smem[r1][c0]), a_lo[1], a_hi[1]);
                unpack_u16(*reinterpret_cast<const uint16_t*>(&Zp_smem[r0][c1]), a_lo[2], a_hi[2]);
                unpack_u16(*reinterpret_cast<const uint16_t*>(&Zp_smem[r1][c1]), a_lo[3], a_hi[3]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    mma_m16n8k16(s_acc[mt][nt], a_lo, q_lo[kt][nt]);
                    mma_m16n8k16(s_acc[mt][nt], a_hi, q_hi[kt][nt]);
                }
            }
        }

        if (warp_id < HALF_W) {
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = mt * 16 + gid, r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    int c0 = nt * 8 + tgp * 2;
                    S_red[warp_id][r0][c0]     = s_acc[mt][nt][0];
                    S_red[warp_id][r0][c0 + 1] = s_acc[mt][nt][1];
                    S_red[warp_id][r1][c0]     = s_acc[mt][nt][2];
                    S_red[warp_id][r1][c0 + 1] = s_acc[mt][nt][3];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ph = 1; ph < RED_PHASES; ++ph) {
            if (warp_id >= ph * HALF_W && warp_id < (ph + 1) * HALF_W) {
                int wd = warp_id - ph * HALF_W;
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int r0 = mt * 16 + gid, r1 = r0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        int c0 = nt * 8 + tgp * 2;
                        S_red[wd][r0][c0]     += s_acc[mt][nt][0];
                        S_red[wd][r0][c0 + 1] += s_acc[mt][nt][1];
                        S_red[wd][r1][c0]     += s_acc[mt][nt][2];
                        S_red[wd][r1][c0 + 1] += s_acc[mt][nt][3];
                    }
                }
            }
            __syncthreads();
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
            P_smem[h][lane] = p_h;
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
            float sc0 = scale_smem[gid];
            float sc1 = scale_smem[gid + 8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                u_lo[nt][0] *= sc0; u_lo[nt][1] *= sc0; u_lo[nt][2] *= sc1; u_lo[nt][3] *= sc1;
                u_hi[nt][0] *= sc0; u_hi[nt][1] *= sc0; u_hi[nt][2] *= sc1; u_hi[nt][3] *= sc1;
            }
        }

        uint32_t p_frag[2][4];
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int tb = kp * 16 + tgp * 2;
            p_frag[kp][0] = *reinterpret_cast<const uint32_t*>(&P_smem[gid][tb]);
            p_frag[kp][1] = *reinterpret_cast<const uint32_t*>(&P_smem[gid + 8][tb]);
            p_frag[kp][2] = *reinterpret_cast<const uint32_t*>(&P_smem[gid][tb + 8]);
            p_frag[kp][3] = *reinterpret_cast<const uint32_t*>(&P_smem[gid + 8][tb + 8]);
        }

        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int t0 = kp * 16 + tgp * 2;
            int t1 = t0 + 8;
            #pragma unroll
            for (int gh = 0; gh < 2; ++gh) {
                int c_aligned = warp_id * KW + gh * 32 + gid * 4;
                uint32_t w_t0_0 = *reinterpret_cast<const uint32_t*>(&Zp_smem[t0    ][c_aligned]);
                uint32_t w_t0_1 = *reinterpret_cast<const uint32_t*>(&Zp_smem[t0 + 1][c_aligned]);
                uint32_t w_t1_0 = *reinterpret_cast<const uint32_t*>(&Zp_smem[t1    ][c_aligned]);
                uint32_t w_t1_1 = *reinterpret_cast<const uint32_t*>(&Zp_smem[t1 + 1][c_aligned]);

                uint32_t b_lo[2], b_hi[2];
                unpack_pair_spread(__byte_perm(w_t0_0, w_t0_1, 0x0400u), b_lo[0], b_hi[0]);
                unpack_pair_spread(__byte_perm(w_t1_0, w_t1_1, 0x0400u), b_lo[1], b_hi[1]);
                mma_m16n8k16(u_lo[gh * 4 + 0], p_frag[kp], b_lo);
                mma_m16n8k16(u_hi[gh * 4 + 0], p_frag[kp], b_hi);

                unpack_pair_spread(__byte_perm(w_t0_0, w_t0_1, 0x0501u), b_lo[0], b_hi[0]);
                unpack_pair_spread(__byte_perm(w_t1_0, w_t1_1, 0x0501u), b_lo[1], b_hi[1]);
                mma_m16n8k16(u_lo[gh * 4 + 1], p_frag[kp], b_lo);
                mma_m16n8k16(u_hi[gh * 4 + 1], p_frag[kp], b_hi);

                unpack_pair_spread(__byte_perm(w_t0_0, w_t0_1, 0x0602u), b_lo[0], b_hi[0]);
                unpack_pair_spread(__byte_perm(w_t1_0, w_t1_1, 0x0602u), b_lo[1], b_hi[1]);
                mma_m16n8k16(u_lo[gh * 4 + 2], p_frag[kp], b_lo);
                mma_m16n8k16(u_hi[gh * 4 + 2], p_frag[kp], b_hi);

                unpack_pair_spread(__byte_perm(w_t0_0, w_t0_1, 0x0703u), b_lo[0], b_hi[0]);
                unpack_pair_spread(__byte_perm(w_t1_0, w_t1_1, 0x0703u), b_lo[1], b_hi[1]);
                mma_m16n8k16(u_lo[gh * 4 + 3], p_frag[kp], b_lo);
                mma_m16n8k16(u_hi[gh * 4 + 3], p_frag[kp], b_hi);
            }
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
    const int r0 = gid, r1 = gid + 8;
    #pragma unroll
    for (int gh = 0; gh < 2; ++gh) {
        int c_base = warp_id * KW + gh * 32 + tgp * 8;
        int b4 = gh * 4;
        *reinterpret_cast<float4*>(U_base + r0 * R + c_base) =
            make_float4(u_lo[b4+0][0]*SCALE_DN, u_lo[b4+1][0]*SCALE_DN, u_lo[b4+2][0]*SCALE_DN, u_lo[b4+3][0]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r0 * R + c_base + 4) =
            make_float4(u_lo[b4+0][1]*SCALE_DN, u_lo[b4+1][1]*SCALE_DN, u_lo[b4+2][1]*SCALE_DN, u_lo[b4+3][1]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r1 * R + c_base) =
            make_float4(u_lo[b4+0][2]*SCALE_DN, u_lo[b4+1][2]*SCALE_DN, u_lo[b4+2][2]*SCALE_DN, u_lo[b4+3][2]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r1 * R + c_base + 4) =
            make_float4(u_lo[b4+0][3]*SCALE_DN, u_lo[b4+1][3]*SCALE_DN, u_lo[b4+2][3]*SCALE_DN, u_lo[b4+3][3]*SCALE_DN);

        *reinterpret_cast<float4*>(U_base + r0 * R + R2 + c_base) =
            make_float4(u_hi[b4+0][0]*SCALE_DN, u_hi[b4+1][0]*SCALE_DN, u_hi[b4+2][0]*SCALE_DN, u_hi[b4+3][0]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r0 * R + R2 + c_base + 4) =
            make_float4(u_hi[b4+0][1]*SCALE_DN, u_hi[b4+1][1]*SCALE_DN, u_hi[b4+2][1]*SCALE_DN, u_hi[b4+3][1]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r1 * R + R2 + c_base) =
            make_float4(u_hi[b4+0][2]*SCALE_DN, u_hi[b4+1][2]*SCALE_DN, u_hi[b4+2][2]*SCALE_DN, u_hi[b4+3][2]*SCALE_DN);
        *reinterpret_cast<float4*>(U_base + r1 * R + R2 + c_base + 4) =
            make_float4(u_hi[b4+0][3]*SCALE_DN, u_hi[b4+1][3]*SCALE_DN, u_hi[b4+2][3]*SCALE_DN, u_hi[b4+3][3]*SCALE_DN);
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

}
