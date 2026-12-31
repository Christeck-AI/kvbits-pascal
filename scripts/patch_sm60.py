import re, sys
p = sys.argv[1]
src = open(p).read()

mma_old = re.search(r'__device__ __forceinline__ void mma_tf32_m16n8k8\(.*?\n\}\n', src, re.S).group(0)
mma_new = '''// Pascal (sm_60) replacement: emulate mma.sync m16n8k8 tf32 with shuffles + FMA.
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
'''
src = src.replace(mma_old, mma_new)

src = src.replace('''    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\\n" : "=r"(r) : "f"(x));
    return r;''', '''    return __float_as_uint(x);  // sm_60: no tf32; keep full fp32 (more precise)''')

src = src.replace('''            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n"
                         :: "r"(smem_addr), "l"(gmem_addr), "r"(src_sz));''',
'''            // sm_60: synchronous 16B copy instead of cp.async
            if (src_sz == 16) {
                *reinterpret_cast<uint4*>(&Zp_smem[stage][r][load_k0]) =
                    *reinterpret_cast<const uint4*>(gmem_addr);
            } else {
                *reinterpret_cast<uint4*>(&Zp_smem[stage][r][load_k0]) = make_uint4(0,0,0,0);
            }
            (void)smem_addr;''')
src = src.replace('asm volatile("cp.async.commit_group;\\n");', '// sm_60: no cp.async groups')
src = src.replace('asm volatile("cp.async.wait_group 1;\\n");', '__syncthreads();  // sm_60: tile load is synchronous')
src = src.replace('asm volatile("cp.async.wait_group 0;\\n");', '__syncthreads();  // sm_60: tile load is synchronous')
open(p, 'w').write(src)
print('patched')
src=open(p).read()

# m16n8k16 f16 mma -> shuffle+FMA emulation
import re as _re
_old=_re.search(r'__device__ __forceinline__ void mma_m16n8k16\(.*?\n\}\n', src, _re.S)
if _old:
    _new = """// Pascal (sm_60): emulate mma m16n8k16 f16 with shuffles + FMA.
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
"""
    src = src.replace(_old.group(0), _new)
    open(p, 'w').write(src)
    print('patched m16n8k16')


# --- Phase 2 (2026-12-30): fit Pascal shared memory (48 KiB/block on GP100).
# Upstream R2=768 wants 86,448 B dynamic smem (double-buffered Zp tile +
# Cos/Sin tables + score reduction). Pascal caps dynamic smem at 48 KiB/block,
# so the kernel would compile but never launch. Changes, semantics preserved:
#  1. Single-stage Zp tile (no cp.async on sm_60, so double buffering buys no
#     async overlap; the tile load is synchronous either way).
#  2. CosT/SinT read from global (L1/L2-resident 32x64 fp32 tables, identical
#     every tile) instead of smem copies.
# Result R2=768: 25,088 (Zp) + 8,192 (alpha/beta/P work) + 13,056 (S_red)
# + 384 (misc) = 46,720 B <= 48 KiB. R2=1024 would be 50,560 B: dispatch
# refuses it (-3) instead of failing at launch.
src = open(p).read()
def _rep(old, new, what):
    global src
    assert old in src, f"phase2 patch: pattern not found: {what}"
    src = src.replace(old, new, 1)

_rep('''    return ((2 * BT * ZP_STRIDE + 15) & ~size_t(15)) +
           2 * BT * 65 * sizeof(uint32_t) +
           2 * 64 * BH * sizeof(uint32_t) +''',
'''    // sm_60 phase 2: single-stage Zp tile, Cos/Sin from global (see patch_sm60.py)
    return ((BT * ZP_STRIDE + 15) & ~size_t(15)) +
           2 * 64 * BH * sizeof(uint32_t) +''', "smem_bytes")

_rep('''    uint8_t (*Zp_smem)[BT][ZP_STRIDE] = reinterpret_cast<uint8_t (*)[BT][ZP_STRIDE]>(smem_raw);
    size_t off = (2 * BT * ZP_STRIDE + 15) & ~size_t(15);
    uint32_t (*CosT_smem)[65] = reinterpret_cast<uint32_t (*)[65]>(smem_raw + off); off += BT * 65 * sizeof(uint32_t);
    uint32_t (*SinT_smem)[65] = reinterpret_cast<uint32_t (*)[65]>(smem_raw + off); off += BT * 65 * sizeof(uint32_t);
''',
'''    // sm_60 phase 2: one Zp tile stage; CosT/SinT stay in global memory.
    uint8_t (*Zp_smem)[ZP_STRIDE] = reinterpret_cast<uint8_t (*)[ZP_STRIDE]>(smem_raw);
    size_t off = (BT * ZP_STRIDE + 15) & ~size_t(15);
''', "smem layout")

_rep('''    for (int idx = tid; idx < BT * 64; idx += NUM_WARPS * 32) {
        CosT_smem[idx >> 6][idx & 63] = to_tf32(CosT[idx]);
        SinT_smem[idx >> 6][idx & 63] = to_tf32(SinT[idx]);
    }
''', '', "cos/sin preload")

src = src.replace('Zp_smem[stage][', 'Zp_smem[')
src = _re.sub(r'CosT_smem\[(\w+)\]\[(\w+)\]', r'to_tf32(CosT[\1 * 64 + \2])', src)
src = _re.sub(r'SinT_smem\[(\w+)\]\[(\w+)\]', r'to_tf32(SinT[\1 * 64 + \2])', src)
assert 'CosT_smem' not in src and 'SinT_smem' not in src and 'Zp_smem[stage]' not in src

_rep('''    if (total_iters > 0) issue_tile_load(0, split);
    if (total_iters > 1) issue_tile_load(1, split + NS);
    __syncthreads();
''', '''    __syncthreads();  // sm_60 phase 2: single-stage, tile loads happen in-loop
''', "preload")

_rep('''        const int stage = iter & 1;
        const int tile_idx = split + iter * NS;
        const int tile_t0 = tile_idx * BT;

        if (iter + 1 < total_iters) {
            __syncthreads();  // sm_60: tile load is synchronous
        } else {
            __syncthreads();  // sm_60: tile load is synchronous
        }
''', '''        const int tile_idx = split + iter * NS;
        const int tile_t0 = tile_idx * BT;

        // sm_60 phase 2: synchronous single-stage load, then barrier.
        issue_tile_load(0, tile_idx);
        __syncthreads();
''', "loop head")

_rep('''        __syncthreads();
        if (iter + 2 < total_iters) {
            issue_tile_load(stage, split + (iter + 2) * NS);
        }
''', '''        __syncthreads();  // sm_60 phase 2: all reads done before next tile overwrites Zp_smem
''', "loop tail")

_rep('''    constexpr size_t smem = online_smem_bytes<R2, NW>();
    static bool attr_set = false;''',
'''    constexpr size_t smem = online_smem_bytes<R2, NW>();
    if (smem > 49152) return -3;  // sm_60: 48 KiB dynamic smem/block cap (R2=1024 does not fit)
    static bool attr_set = false;''', "dispatch guard")

open(p, 'w').write(src)
print('patched phase2 smem fit')
