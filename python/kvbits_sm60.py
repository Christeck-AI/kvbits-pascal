#!/usr/bin/env python3
"""KVBits-Pascal phase 2 wiring: run the fused online decode kernel on sm_60.

Why ctypes and not torch cpp_extension: upstream already defines the exact
ctypes ABI for this kernel (decode_kernel._load_online_cuda sets argtypes for
launch_fused_online / launch_finalize_u and Decoder.passes calls them with
raw data_ptr()s). Our online_sm60.cu exports the identical symbols, so the
smallest correct wiring is: load our .so with the same signatures, construct
the upstream Decoder, then flip it into its "cuda online" mode pointing at
our library. No kvbits-src file is modified; everything below is either our
code or in-process monkeypatching, documented here.

Two upstream pieces cannot run on Pascal and are replaced in-process:
1. _load_online_cuda() gates major>=8 and returns None on sm_60, so a plain
   Decoder(cfg={'ONLINE': 1}) silently lands in online_mode='none' (the
   Triton two-pass path). make_sm60_decoder() builds that Decoder, then sets
   the fields Decoder.__init__ would have set for online_mode='cuda'
   (splits, cosB/sinB block tables, M/Lsum/L16/U buffers) with our lib.
2. Decoder.passes() calls the Triton kernel _select_blocks even on the CUDA
   online path (SKIP=False there). Triton has no sm_60 backend, so we swap
   decode_kernel._select_blocks for a pure-torch equivalent (same math:
   merge per-split max/sum with exact sinks/window stats). It is a tiny
   [B, splits, H] reduction; torch overhead is measured in the microbench,
   not hidden.

Plus the phase-1 shim: torch 2.5.1 (last cu121/sm_60 line) lacks
torch.mm/bmm(out_dtype=...), which upstream cache.py:242 and
decode_kernel.passes() use. install_shims() emulates it exactly for
fp16->fp32 (conversion is exact, accumulation in fp32 as requested).

Geometry contract (Qwen3-4B codec, verified phase 1): Decoder is built with
r = codec.r_layer = 1536 (not r=4096; 4096 is the shared code width, each
layer reads a 1536-wide slice: g2 global bytes + band at s2, see Layer.g2/s2
and cache._attend_cpu). Kernel template R2 = r/2 = 768, Hq=32 (BH=16 head
tiles x2), Hkv=8, d=128, sinks=4, window=128. Zp rows are codec.r/2 = 2048
bytes; the kernel reads its 768-byte slice via (g2, s2, r2_stride=2048).
"""
from __future__ import annotations

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None


def load_lib(path: str | None = None) -> ctypes.CDLL:
    """Load libkvbits_sm60.so with the upstream ctypes signatures."""
    global _LIB
    if _LIB is not None and path is None:
        return _LIB
    so = path or os.path.join(_HERE, "libkvbits_sm60.so")
    if not os.path.isfile(so):
        raise FileNotFoundError(
            f"{so} not found; build it with: nvcc -O3 -arch=sm_60 --cudart shared "
            f"-shared -Xcompiler -fPIC online_sm60.cu -o libkvbits_sm60.so")
    lib = ctypes.CDLL(so)
    vp, ci, cl = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    # Identical to kvbits.decode_kernel._load_online_cuda (upstream ABI).
    lib.launch_fused_online.argtypes = [
        ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, cl, ci, ci, ci, ci, vp,
    ]
    lib.launch_fused_online.restype = ci
    lib.launch_finalize_u.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_finalize_u.restype = ci
    _LIB = lib
    return lib


def install_shims() -> None:
    """torch 2.5.1 compat: mm/bmm out_dtype emulation (phase 1, measured)."""
    if getattr(torch.mm, "_kvbits_sm60_shim", False):
        return
    orig_mm, orig_bmm = torch.mm, torch.bmm
    # Cache converted RHS weights: upstream calls bmm(u, WV, out_dtype=fp32)
    # every layer-step with the same static codec WV; converting 1.57M fp16
    # each time cost ~0.026 ms/layer measured (phase2_profile). Key includes
    # tensor version so an in-place mutation invalidates the entry.
    _rhs_cache: dict = {}

    def _rhs(b, out_dtype):
        if b.dtype == out_dtype:
            return b
        key = (b.data_ptr(), tuple(b.shape), b.dtype, out_dtype, b._version)
        hit = _rhs_cache.get(key)
        if hit is None:
            hit = b.to(out_dtype)
            _rhs_cache[key] = hit
        return hit

    def mm(a, b, *args, out_dtype=None, **kwargs):
        if out_dtype is None:
            return orig_mm(a, b, *args, **kwargs)
        return orig_mm(a.to(out_dtype), _rhs(b, out_dtype), *args, **kwargs)

    def bmm(a, b, *args, out_dtype=None, **kwargs):
        if out_dtype is None:
            return orig_bmm(a, b, *args, **kwargs)
        return orig_bmm(a.to(out_dtype), _rhs(b, out_dtype), *args, **kwargs)

    mm._kvbits_sm60_shim = True  # type: ignore[attr-defined]
    torch.mm, torch.bmm = mm, bmm


class _SelectBlocksTorch:
    """Drop-in for the Triton _select_blocks kernel, SKIP=False path only.

    Upstream call (Decoder.passes, cuda online):
        _select_blocks[(Bsz,)](M, Lsum, me, le, Mt, InvLt, Lcoded, Lkept,
                               ActIdx, ActCount, splits, nb_sub, 0.0,
                               H=Hq, BLK=256, SKIP=False, num_warps=4)
    M/Lsum: [B, nb_sub, H] per-split (max, sum exp2(s-m_split)) over coded
    tokens; me/le: [B, H] exact sinks/window (max, sum). Writes, per [B, H]:
      Mt     = max(max_split M, me)
      Lcoded = sum_split Lsum * exp2(M - Mt)
      InvLt  = 1 / (Lcoded + le * exp2(me - Mt))   (0 if denominator 0)
      Lkept  = Lcoded                              (SKIP=False)
    ActIdx/ActCount are unused when SKIP=False. -inf splits contribute 0:
    exp2(-inf - Mt) = 0 when Mt finite; if Mt is -inf (no coded and no exact
    tokens) safe_mt=0 keeps exp2(-inf)=0 and InvLt=0, matching upstream.
    """

    def __getitem__(self, grid):
        def run(M_in, L_in, Me, Le, Mt_out, InvLt_out, Lcoded_out, Lkept_out,
                ActIdx, ActCount, nb_sub, NB_SUB, skip_eps,
                H=None, BLK=None, SKIP=False, num_warps=None):
            if SKIP:
                raise NotImplementedError("sm60 select_blocks: SKIP path not ported (phase 2 uses exact)")
            Bsz = M_in.shape[0]
            m = M_in[:Bsz, :nb_sub]          # [B, nb_sub, H]
            l = L_in[:Bsz, :nb_sub]
            # Upstream passes me/le as [H] when B=1 (Decoder.__call__ 2D-q
            # path) and [B, H] when batched; the Triton kernel only sees
            # pointers. Reshape explicitly -- slicing Me[:Bsz] on a 1D
            # tensor would broadcast head 0 to every head (measured bug,
            # phase2_diag4: exact-only rel err 0.031).
            me = Me.reshape(Bsz, -1)
            le = Le.reshape(Bsz, -1)
            mc = m.amax(dim=1)               # [B, H]
            mt = torch.maximum(mc, me)
            safe_mt = torch.where(torch.isinf(mt), torch.zeros_like(mt), mt)
            lc = (l * torch.exp2(m - safe_mt[:, None, :])).sum(dim=1)
            lt = lc + le * torch.exp2(me - safe_mt)
            inv_lt = torch.where(lt > 0, 1.0 / lt, torch.zeros_like(lt))
            Mt_out.reshape(Bsz, -1).copy_(mt)
            InvLt_out.reshape(Bsz, -1).copy_(inv_lt)
            Lcoded_out.reshape(Bsz, -1).copy_(lc)
            Lkept_out.reshape(Bsz, -1).copy_(lc)
        return run


def install_select_blocks() -> None:
    """Swap upstream Triton _select_blocks for the torch equivalent (in-process)."""
    from kvbits import decode_kernel
    if not isinstance(decode_kernel._select_blocks, _SelectBlocksTorch):
        decode_kernel._select_blocks = _SelectBlocksTorch()


def make_sm60_decoder(codec, max_len: int, device: torch.device, splits: int = 8,
                      lib_path: str | None = None):
    """Upstream Decoder flipped into CUDA-online mode with our sm_60 kernel.

    splits: number of sequence splits (grid.y). Each split writes a partial
    U [Hq, r] fp32 block, so splits trades parallelism against U traffic
    (splits*32*1536*4 B written + read per layer-step). Tuned in microbench;
    correctness must be splits-invariant within fp16 tolerance.
    """
    install_shims()
    install_select_blocks()
    from kvbits.decode_kernel import Decoder
    import triton  # stub or real; only cdiv is used on this path

    dev = torch.device(device)
    dec = Decoder(codec.r_layer, codec.H_q, codec.H_kv, codec.d, codec.theta,
                  max_len, dev, cfg={"ONLINE": 1, "ONLINE_MODE": "cuda"},
                  skip_eps=0.0, B=1, inv_freq=codec.inv_freq)
    # On sm_60 the constructor's _load_online_cuda returned None; set exactly
    # what its online_mode='cuda' branch would have set (decode_kernel.py
    # Decoder.__init__), with our library instead of a freshly compiled one.
    dec._cuda_lib = load_lib(lib_path)
    dec.online_mode = "cuda"
    dec.online = True
    dec.splits = int(splits)
    dec.nb_sub = dec.splits
    max_tiles32 = triton.cdiv(max_len + 64, 32)
    blk_off = (torch.arange(max_tiles32, device=dev, dtype=torch.float64) * 32.0)[:, None] \
        * dec.inv.double()[None, :]
    dec.cosB = blk_off.cos().float().contiguous()
    dec.sinB = blk_off.sin().float().contiguous()
    B, Hq, r = 1, dec.Hq, dec.r
    dec.S = None  # two-pass score buffer not used online; free it
    dec.M = torch.empty(B, dec.nb_sub, Hq, device=dev)
    dec.Lsum = torch.empty(B, dec.nb_sub, Hq, device=dev)
    dec.L16 = torch.empty(B, dec.splits, Hq, device=dev)
    dec.ActIdx = torch.empty(B, 1, dtype=torch.int32, device=dev)
    dec.U = torch.empty(B, dec.splits, Hq, r, device=dev)
    return dec


def attach_to_cache(cache, splits: int = 8, lib_path: str | None = None):
    """Replace a KVBitsCache's decoder with the sm_60 kernel decoder."""
    cache.dec = make_sm60_decoder(cache.codec, cache.max_len, cache.codec.device,
                                  splits=splits, lib_path=lib_path)
    return cache.dec


# ---------------------------------------------------------------------------
# Phase 2b fast path: 8 launches/layer instead of ~40 torch ops.
# Profile (PHASE2B-KERNEL.md): at S=1024 the old path is CPU/launch-bound
# (full 1.013 ms, kernel 0.109, CPU enqueue 1.042 ms/call); prep/select/
# exact-window torch pieces cost 0.32/0.26/0.12 ms isolated. FastDecoder
# replicates Decoder.__call__ semantics (B=1, Hq=32, Hkv=8, d=128, r=1536)
# with preallocated buffers and aux kernels from libkvbits_sm60_v2.so:
#   WK bmm (sK and x2 folded into a cached per-layer WK copy)
#   -> prep_abcs (A/B/cst/qs) -> exact_window (me/le/oe)
#   -> fused_online v2 (HFMA2; QT head-major [H, R] = WK bmm output)
#   -> select_blocks CUDA -> finalize_u -> WV bmm fp16 -> epilogue.
# Declared numerics vs phase-2 path: WK*sK*2 rounded to fp16 once per
# layer (vs q*sK fp32->fp16 per token); WV bmm fp16 output (cuBLAS fp32
# accumulation, fp16 rounding) vs out_dtype=fp32; HFMA2 fp16 partial
# accumulation in the fused kernel (chunked, see online_sm60_v2.cu);
# exact-window/prep fp32 with different summation order. Gate: same
# phase-2 tolerances vs the fp32 reference (PHASE2B-KERNEL.md).
# ---------------------------------------------------------------------------

_LIB_V2 = None


def load_lib_v2(path: str | None = None) -> ctypes.CDLL:
    global _LIB_V2
    if _LIB_V2 is not None and path is None:
        return _LIB_V2
    so = path or os.path.join(_HERE, "libkvbits_sm60_v2.so")
    if not os.path.isfile(so):
        raise FileNotFoundError(
            f"{so} not found; build it with: nvcc -O3 -arch=sm_60 --cudart shared "
            f"-shared -Xcompiler -fPIC -maxrregcount=192 online_sm60_v2.cu "
            f"-o libkvbits_sm60_v2.so")
    lib = ctypes.CDLL(so)
    vp, ci, cl, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    lib.launch_fused_online.argtypes = [
        ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, cl, ci, ci, ci, ci, vp,
    ]
    lib.launch_fused_online.restype = ci
    lib.launch_finalize_u.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_finalize_u.restype = ci
    lib.launch_prep_abcs.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, cf, ci, vp]
    lib.launch_prep_abcs.restype = ci
    lib.launch_exact_window.argtypes = [vp, vp, vp, vp, vp, vp, ci, vp]
    lib.launch_exact_window.restype = ci
    lib.launch_select_blocks.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp]
    lib.launch_select_blocks.restype = ci
    lib.launch_epilogue.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.launch_epilogue.restype = ci
    _LIB_V2 = lib
    return lib


class FastDecoder:
    """Drop-in for Decoder.__call__ (B=1) on the phase-2b fast path."""

    def __init__(self, codec, max_len: int, device, splits: int = 28,
                 lib_path: str | None = None):
        assert (codec.H_q, codec.H_kv, codec.d, codec.r_layer) == (32, 8, 128, 1536), \
            "FastDecoder geometry is the Qwen3-4B codec contract only"
        self.codec = codec
        self.dev = torch.device(device)
        self.splits = int(splits)
        self.online = True
        self.online_mode = "cuda-fast"
        self.lib = load_lib_v2(lib_path)
        # Reuse make_sm60_decoder for cosT/sinT/cosB/sinB + split buffers.
        # Its _cuda_lib is unused here (FastDecoder launches via load_lib_v2;
        # QT layout differs between the libraries, never mix them).
        self.dec = make_sm60_decoder(codec, max_len, self.dev, splits=splits)
        self.scale = self.dec.scale
        dev = self.dev
        self.qh = torch.empty(32, 1536, dtype=torch.float16, device=dev)
        self.A = torch.empty(64, 32, device=dev)
        self.B = torch.empty(64, 32, device=dev)
        self.cst = torch.empty(32, device=dev)
        self.qs = torch.empty(32, 128, device=dev)
        self.me = torch.empty(32, device=dev)
        self.le = torch.empty(32, device=dev)
        self.oe = torch.empty(32, 128, device=dev)
        self.coded_mass = torch.empty(32, device=dev)
        self.u_hkv = torch.empty(8, 4, 1536, dtype=torch.float16, device=dev)
        self.oc = torch.empty(8, 4, 128, dtype=torch.float16, device=dev)
        self.heads = torch.arange(32, device=dev) // 4
        self._layer_cache: dict = {}

    def _layer_plan(self, ly):
        key = id(ly)
        plan = self._layer_cache.get(key)
        if plan is None:
            # WK with sK (per kv-head scalar) and the QT factor 2 folded in.
            wk2 = (ly.WK.float() * ly.sK[:, None, None] * 2.0).half().contiguous()
            mu_heads = ly.mu[self.heads].float().contiguous()
            cv_heads = ly.cV_f[self.heads].float().contiguous()
            g2 = 768 if ly.g2 < 0 else ly.g2
            s2 = 0 if ly.g2 < 0 else ly.s2
            plan = (ly, wk2, mu_heads, cv_heads, g2, s2)  # ly ref: no ABA
            self._layer_cache[key] = plan
        return plan

    def __call__(self, q, ly, Zp, t_lo: int, t_hi: int, kx, vx, z_bar=None):
        assert q.shape == (32, 128) and q.dtype == torch.float16 and q.is_contiguous()
        assert kx.shape[1] <= 256 and kx.dtype == torch.float16
        _, wk2, mu_heads, cv_heads, g2, s2 = self._layer_plan(ly)
        dec, lib = self.dec, self.lib
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        n = max(0, t_hi - t_lo)
        torch.bmm(q.view(8, 4, 128), wk2, out=self.qh.view(8, 4, 1536))
        rc = lib.launch_prep_abcs(
            q.data_ptr(), self.qh.data_ptr(), mu_heads.data_ptr(),
            ly.cK_f.data_ptr(), self.A.data_ptr(), self.B.data_ptr(),
            self.cst.data_ptr(), self.qs.data_ptr(), self.scale, 1536, stream)
        if rc != 0:
            raise RuntimeError(f"launch_prep_abcs failed {rc}")
        rc = lib.launch_exact_window(
            self.qs.data_ptr(), kx.data_ptr(), vx.data_ptr(),
            self.me.data_ptr(), self.le.data_ptr(), self.oe.data_ptr(),
            kx.shape[1], stream)
        if rc != 0:
            raise RuntimeError(f"launch_exact_window failed {rc}")
        rc = lib.launch_fused_online(
            768, Zp.data_ptr(), self.qh.data_ptr(), self.A.data_ptr(),
            self.B.data_ptr(), self.cst.data_ptr(), dec.cosT.data_ptr(),
            dec.sinT.data_ptr(), dec.cosB.data_ptr(), dec.sinB.data_ptr(),
            self.me.data_ptr(), dec.U.data_ptr(), dec.M.data_ptr(),
            dec.Lsum.data_ptr(), dec.L16.data_ptr(), 1, 32, t_lo, n,
            Zp.shape[-1], 0, g2, s2, self.splits, self.splits, stream)
        if rc != 0:
            raise RuntimeError(f"launch_fused_online v2 failed {rc}")
        rc = lib.launch_select_blocks(
            dec.M.data_ptr(), dec.Lsum.data_ptr(), self.me.data_ptr(),
            self.le.data_ptr(), dec.Mt.data_ptr(), dec.InvLt.data_ptr(),
            dec.Lcoded.data_ptr(), dec.Lkept.data_ptr(),
            self.coded_mass.data_ptr(), self.splits, stream)
        if rc != 0:
            raise RuntimeError(f"launch_select_blocks failed {rc}")
        rc = lib.launch_finalize_u(
            dec.U.data_ptr(), dec.M.data_ptr(), dec.L16.data_ptr(),
            dec.Mt.data_ptr(), dec.InvLt.data_ptr(), self.u_hkv.data_ptr(),
            1, self.splits, self.splits, 32, 8, 1536, stream)
        if rc != 0:
            raise RuntimeError(f"launch_finalize_u failed {rc}")
        torch.bmm(self.u_hkv, ly.WV, out=self.oc)
        out = torch.empty(32, 128, device=self.dev)
        rc = lib.launch_epilogue(
            self.oc.data_ptr(), self.oe.data_ptr(), self.me.data_ptr(),
            dec.Mt.data_ptr(), dec.InvLt.data_ptr(), self.coded_mass.data_ptr(),
            ly.sV.data_ptr(), cv_heads.data_ptr(), out.data_ptr(), stream)
        if rc != 0:
            raise RuntimeError(f"launch_epilogue failed {rc}")
        return out


def attach_fast_to_cache(cache, splits: int = 28, lib_path: str | None = None):
    cache.dec = FastDecoder(cache.codec, cache.max_len, cache.codec.device,
                            splits=splits, lib_path=lib_path)
    return cache.dec
