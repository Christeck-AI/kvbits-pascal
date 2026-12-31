#!/usr/bin/env python3
"""Phase 4b: correctness + microbench of online_sm60_qwen4.cu (Qwen4 geometry).
Oracle: torch fp32 attention over the 4a reconstruction Khat/Vhat from codes,
using the real r2048 codec layer slices (centre/mu/D from the .bin) and random
codes/q, plus exact sink/window rows. Also r1024 with its codec.
Microbench: ms/layer dense n=1k/8k/32k/64k and QSA-capped n=2048 (+132 exact),
vs torch SDPA exact fp16 (GQA). Median of repeats, CUDA events.
"""
import ctypes, json, pathlib, struct, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
DEV = "cuda:0"
HQ, HKV, HD = 16, 2, 256
SCALE = 1.0 / 16.0

def load_codec(path):
    blob = pathlib.Path(path).read_bytes()
    assert blob[:4] == b"KVB1"
    r, nl = struct.unpack_from("<II", blob, 4)
    off = 12
    layers = struct.unpack_from("<%dI" % nl, blob, off); off += 4 * nl
    step = np.frombuffer(blob, np.float32, r, off).copy(); off += 4 * r
    out = {"r": r, "layers": layers, "step": step, "per": []}
    for li in range(nl):
        centre = np.frombuffer(blob, np.float32, 1024, off).copy(); off += 4096
        mu = np.frombuffer(blob, np.float32, 128, off).copy(); off += 512
        E = np.frombuffer(blob, np.float16, 1024 * r, off).reshape(1024, r).copy(); off += 2048 * r
        D = np.frombuffer(blob, np.float16, r * 1024, off).reshape(r, 1024).copy(); off += 2048 * r
        out["per"].append({"centre": centre, "mu": mu, "E": E, "D": D})
    assert off == len(blob)
    return out

def rope_mu(mu_g, pos):
    # mu_g [64] -> [n,64] rotated NEOX theta 1e7, double angles
    i = np.arange(32, dtype=np.float64)
    ang = pos[:, None].astype(np.float64) * (1e7 ** (-2.0 * i / 64.0))[None]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    a = np.tile(mu_g[:32], (len(pos), 1)); b = np.tile(mu_g[32:], (len(pos), 1))
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=1)

class Kernel:
    def __init__(self, so):
        self.lib = ctypes.CDLL(str(so))
        vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        self.lib.launch_qwen4_attn.argtypes = [ci] + [vp] * 11 + [ci, ci, cf] + [vp] * 10
        self.lib.launch_qwen4_attn.restype = ci
    def run(self, r, codes, idx, pos, q, DKt, DVt, centreK, centreV, mu, Kx, Vx, ws, out):
        n = codes.shape[0] if idx is None else idx.shape[0]
        E = 0 if Kx is None else Kx.shape[0]
        def p(t): return t.data_ptr() if t is not None else None
        rc = self.lib.launch_qwen4_attn(
            r, p(codes), p(idx), p(pos), p(q), p(DKt), p(DVt), p(centreK), p(centreV), p(mu),
            p(Kx), p(Vx), n, E, SCALE,
            p(ws["qt"]), p(ws["cst"]), p(ws["S"]), p(ws["P"]), p(ws["U"]),
            p(ws["ml"]), p(ws["ml_e"]), p(ws["acc_e"]), p(out),
            torch.cuda.current_stream().cuda_stream)
        assert rc == 0, rc

def make_ws(r, n):
    return {
        "qt": torch.empty(HQ * r, dtype=torch.float16, device=DEV),
        "cst": torch.empty(n * HQ, dtype=torch.float32, device=DEV),
        "S": torch.empty(HQ * n, dtype=torch.float32, device=DEV),
        "P": torch.empty(HQ * n, dtype=torch.float16, device=DEV),
        "U": torch.empty(33 * HQ * r, dtype=torch.float32, device=DEV),
        "ml": torch.empty(HQ * 2, dtype=torch.float32, device=DEV),
        "ml_e": torch.zeros(HQ * 2, dtype=torch.float32, device=DEV),
        "acc_e": torch.zeros(HQ * HD, dtype=torch.float32, device=DEV),
    }

def layer_tensors(codec, li=0):
    r = codec["r"]; per = codec["per"][li]
    D = torch.from_numpy(per["D"].astype(np.float32))          # [r,1024]
    DK = D[:, :512].reshape(r, HKV, HD)                        # [r,g,d]
    DV = D[:, 512:].reshape(r, HKV, HD)
    DKt = DK.permute(1, 2, 0).contiguous().half().to(DEV)      # [g,d,r]
    DVt = DV.permute(1, 2, 0).contiguous().half().to(DEV)
    centre = torch.from_numpy(per["centre"])                   # [1024]
    centreK = centre[:512].reshape(HKV, HD).contiguous().to(DEV)
    centreV = centre[512:].reshape(HKV, HD).contiguous().to(DEV)
    mu = torch.from_numpy(per["mu"]).reshape(HKV, 64).contiguous().to(DEV)
    return r, DKt, DVt, centreK, centreV, mu, per

def oracle(codec, per, codes_np, pos_np, q_np, Kx_np, Vx_np):
    r = codec["r"]
    nib = np.stack([codes_np & 15, codes_np >> 4], axis=-1).reshape(len(codes_np), r)
    z = 2 * nib.astype(np.float32) - 15                      # [n,r]
    D = per["D"].astype(np.float32); centre = per["centre"]; mu = per["mu"].reshape(HKV, 64)
    xhat = z @ D + centre                                      # [n,1024]
    for g in range(HKV):
        xhat[:, g * 256:g * 256 + 64] += rope_mu(mu[g], pos_np)
    Khat = xhat[:, :512].reshape(-1, HKV, HD)
    Vhat = xhat[:, 512:].reshape(-1, HKV, HD)
    if Kx_np is not None:
        Khat = np.concatenate([Khat, Kx_np], axis=0)
        Vhat = np.concatenate([Vhat, Vx_np], axis=0)
    out = np.zeros((HQ, HD), np.float32)
    for h in range(HQ):
        g = h // 8
        s = SCALE * (Khat[:, g] @ q_np[h])
        p = np.exp(s - s.max()); p /= p.sum()
        out[h] = p @ Vhat[:, g]
    return out

def correctness(kern, codec, label, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    r, DKt, DVt, centreK, centreV, mu, per = layer_tensors(codec, li=3)
    cases = []
    for n, E, use_idx in [(132, 0, False), (1000, 132, False), (2048, 132, True),
                          (8192, 132, False), (333, 17, True), (65536, 132, True)]:
        S = 65536 if use_idx else n
        codes_np = rng.integers(0, 256, (S, r // 2), dtype=np.uint8)
        if use_idx:
            idx_np = np.sort(rng.choice(S, size=n, replace=False)).astype(np.int32)
            pos_np = idx_np.astype(np.int64)
            sel_codes = codes_np[idx_np]
        else:
            idx_np = None; pos_np = np.arange(n, dtype=np.int64); sel_codes = codes_np
        q_np = (rng.standard_normal((HQ, HD)) * 0.5).astype(np.float32)
        if E:
            Kx_np = (rng.standard_normal((E, HKV, HD)) * 0.5).astype(np.float32)
            Vx_np = (rng.standard_normal((E, HKV, HD)) * 0.5).astype(np.float32)
        else:
            Kx_np = Vx_np = None
        ref = oracle(codec, per, sel_codes, pos_np, q_np, Kx_np, Vx_np)
        codes = torch.from_numpy(codes_np).to(DEV)
        idx = torch.from_numpy(idx_np).to(DEV) if use_idx else None
        q = torch.from_numpy(q_np).to(DEV)
        Kx = torch.from_numpy(Kx_np).half().to(DEV) if E else None
        Vx = torch.from_numpy(Vx_np).half().to(DEV) if E else None
        # oracle must see the fp16-rounded exact rows the kernel sees
        if E:
            ref = oracle(codec, per, sel_codes, pos_np, q_np,
                         Kx.float().cpu().numpy(), Vx.float().cpu().numpy())
        ws = make_ws(r, n)
        out = torch.empty(HQ, HD, dtype=torch.float32, device=DEV)
        kern.run(r, codes, idx, None, q, DKt, DVt, centreK, centreV, mu, Kx, Vx, ws, out)
        torch.cuda.synchronize()
        got = out.cpu().numpy()
        cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        cases.append({"n": n, "E": E, "idx": use_idx, "cos": cos, "rel_l2": rel,
                      "max_abs": float(np.abs(got - ref).max())})
        print(label, cases[-1], flush=True)
    return cases

def bench(fn, reps=20, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return {"median_ms": ts[len(ts) // 2], "min_ms": ts[0], "max_ms": ts[-1]}

def microbench(kern, codec, label):
    torch.manual_seed(1); rng = np.random.default_rng(1)
    r, DKt, DVt, centreK, centreV, mu, per = layer_tensors(codec, li=3)
    rows = []
    for n in [1024, 2048, 8192, 32768, 65536]:
        E = 132
        codes = torch.from_numpy(rng.integers(0, 256, (n, r // 2), dtype=np.uint8)).to(DEV)
        q = (torch.randn(HQ, HD, device=DEV) * 0.5)
        Kx = (torch.randn(E, HKV, HD, device=DEV) * 0.5).half()
        Vx = (torch.randn(E, HKV, HD, device=DEV) * 0.5).half()
        ws = make_ws(r, n)
        out = torch.empty(HQ, HD, dtype=torch.float32, device=DEV)
        kb = bench(lambda: kern.run(r, codes, None, None, q, DKt, DVt, centreK, centreV, mu, Kx, Vx, ws, out),
                   reps=20 if n <= 8192 else 10)
        # exact SDPA fp16 over n+E rows, GQA 16q/2kv
        qe = q.half().reshape(1, HQ, 1, HD)
        Ke = (torch.randn(1, HKV, n + E, HD, device=DEV) * 0.5).half()
        Ve = (torch.randn(1, HKV, n + E, HD, device=DEV) * 0.5).half()
        eb = bench(lambda: F.scaled_dot_product_attention(qe, Ke, Ve, enable_gqa=True),
                   reps=20 if n <= 8192 else 10)
        row = {"n": n, "E": E, "kernel": kb, "exact_sdpa": eb,
               "kernel_ms_per_tok_x10": kb["median_ms"] * 10,
               "speedup_vs_exact": eb["median_ms"] / kb["median_ms"]}
        rows.append(row)
        print(label, json.dumps(row), flush=True)
        del codes, Ke, Ve, ws
        torch.cuda.empty_cache()
    return rows

def main():
    so = HERE / "libkvbits_qwen4.so"
    kern = Kernel(so)
    res = {}
    for label, path in [("r2048", HERE / "codec_qwen4_r2048_4a.bin"),
                        ("r1024", HERE / "codec_qwen4_r1024_3e.bin")]:
        codec = load_codec(path)
        res[label] = {"correctness": correctness(kern, codec, label)}
    for label, path in [("r2048", HERE / "codec_qwen4_r2048_4a.bin"),
                        ("r1024", HERE / "codec_qwen4_r1024_3e.bin")]:
        codec = load_codec(path)
        res[label]["microbench"] = microbench(kern, codec, label)
    codec = load_codec(HERE / "codec_qwen4_r2048_4a.bin")
    res["profile_r2048"] = {str(n): profile(kern, codec, n) for n in (2048, 65536)}
    (HERE / "phase4b_kernel_result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("WROTE phase4b_kernel_result.json")

def profile(kern, codec, n):
    from torch.profiler import profile as tprof, ProfilerActivity
    rng = np.random.default_rng(2)
    r, DKt, DVt, centreK, centreV, mu, per = layer_tensors(codec, li=3)
    E = 132
    codes = torch.from_numpy(rng.integers(0, 256, (n, r // 2), dtype=np.uint8)).to(DEV)
    q = torch.randn(HQ, HD, device=DEV) * 0.5
    Kx = (torch.randn(E, HKV, HD, device=DEV) * 0.5).half()
    Vx = (torch.randn(E, HKV, HD, device=DEV) * 0.5).half()
    ws = make_ws(r, n)
    out = torch.empty(HQ, HD, dtype=torch.float32, device=DEV)
    for _ in range(5):
        kern.run(r, codes, None, None, q, DKt, DVt, centreK, centreV, mu, Kx, Vx, ws, out)
    torch.cuda.synchronize()
    with tprof(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            kern.run(r, codes, None, None, q, DKt, DVt, centreK, centreV, mu, Kx, Vx, ws, out)
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        if e.device_time > 0:
            rows[e.key] = round(e.device_time, 1)
    print("PROFILE n", n, json.dumps(rows), flush=True)
    return rows

if __name__ == "__main__":
    main()

