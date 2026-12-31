#!/usr/bin/env python3
"""KVBits-Pascal phase 2c microbench: 2b fast path vs 2c remapped kernel.

Same protocol as phase 2/2b (one P100 150 W, 404 paused, median 5x20,
synthetic seeded values declared): per-layer decode at
S=1024/4096/32768/65536, FastDecoder with libkvbits_sm60_v2.so (2b)
vs libkvbits_sm60_v3.so (2c) at splits=28 (2c also swept 14/56),
vs exact SDPA. Independent repeat of the 2c splits=28 point.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase2_microbench import bench  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--codec", default="codec/kvbits_qwen3-4b_sector1536_r4096_folded.pt")
    ap.add_argument("--kvbits-src", default="$KVBITS_SRC")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--seqs", default="1024,4096,32768,65536")
    ap.add_argument("--out", default="phase2c_microbench_result.json")
    args = ap.parse_args()

    sys.path.insert(0, os.path.expanduser(args.kvbits_src))
    import torch
    import torch.nn.functional as F
    import kvbits
    import kvbits_sm60
    kvbits_sm60.install_shims()
    dev = torch.device(args.device)
    free_b, _ = torch.cuda.mem_get_info(dev)
    print(f"{dev}: {torch.cuda.get_device_name(dev)} free={free_b/2**30:.2f} GiB")
    if free_b < 6 * 2**30:
        print("ERROR: need >=6 GiB free (404 resident?)", file=sys.stderr)
        return 2
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,power.limit,temperature.gpu",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        smi = f"nvidia-smi unavailable: {e}"
    print(smi)

    codec = kvbits.Codec.load(args.codec, device=dev)
    ly = codec.layers[args.layer]
    g = torch.Generator(device="cpu").manual_seed(20261230)
    results = {"gpu": torch.cuda.get_device_name(dev), "nvidia_smi": smi,
               "layer": args.layer, "synthetic_values": True, "seqs": {}}

    for S in [int(x) for x in args.seqs.split(",")]:
        t_lo, t_hi = codec.sinks, S - codec.window
        cache = kvbits.KVBitsCache(codec, max_len=S, dtype=torch.float16)
        with torch.no_grad():
            cache.Zp[0] = torch.randint(0, 256, (S, codec.r // 2), generator=g,
                                        dtype=torch.uint8).to(dev)
            cache.kx[args.layer, 0] = (torch.randn(cache.kx.shape[2:], generator=g) * 0.5).half().to(dev)
            cache.vx[args.layer, 0] = (torch.randn(cache.vx.shape[2:], generator=g) * 0.5).half().to(dev)
            q = (torch.randn(codec.H_q, codec.d, generator=g) * 0.3).half().to(dev)
            kx, vx = cache.kx[args.layer, 0], cache.vx[args.layer, 0]
            row = {"S": S, "n_coded": t_hi - t_lo}

            for name, lib, splits in [
                    ("v2_splits28", "./libkvbits_sm60_v2.so", 28),
                    ("v3_splits14", "./libkvbits_sm60_v3.so", 14),
                    ("v3_splits28", "./libkvbits_sm60_v3.so", 28),
                    ("v3_splits56", "./libkvbits_sm60_v3.so", 56),
                    ("v3_splits28_repeat", "./libkvbits_sm60_v3.so", 28)]:
                fast = kvbits_sm60.FastDecoder(codec, S, dev, splits=splits,
                                               lib_path=lib)
                r = bench(lambda: fast(q, ly, cache.Zp[0], t_lo, t_hi, kx, vx),
                          reps=20)
                row[name] = r
                print(f"[S={S}] {name:20s} median={r['median_ms']:.4f} ms/layer "
                      f"x36={r['median_ms']*36:.2f} x10={r['median_ms']*10:.2f} ms/token-attn")
                del fast

            K = (torch.randn(1, codec.H_kv, S, codec.d, generator=g) * 0.5).half().to(dev)
            V = (torch.randn(1, codec.H_kv, S, codec.d, generator=g) * 0.5).half().to(dev)
            qq = q.view(1, codec.H_q, 1, codec.d)
            row["exact_sdpa"] = bench(
                lambda: F.scaled_dot_product_attention(qq, K, V, enable_gqa=True),
                reps=20)
            print(f"[S={S}] exact SDPA           median={row['exact_sdpa']['median_ms']:.4f} ms/layer")
            del K, V
            torch.cuda.empty_cache()

            v2 = row["v2_splits28"]["median_ms"]
            v3 = row["v3_splits28"]["median_ms"]
            row["ratios"] = {
                "v3_vs_v2": v2 / v3,
                "v3_gain_pct_vs_v2": (1 - v3 / v2) * 100,
                "v3_vs_exact": row["exact_sdpa"]["median_ms"] / v3,
            }
            print(f"[S={S}] v3 vs v2 {row['ratios']['v3_vs_v2']:.3f}x "
                  f"({row['ratios']['v3_gain_pct_vs_v2']:.1f}% faster), "
                  f"vs exact {row['ratios']['v3_vs_exact']:.2f}x")
            results["seqs"][str(S)] = row
            del cache
            torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
