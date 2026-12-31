#!/usr/bin/env python3
"""KVBits-Pascal phase 2c correctness: remapped kernel v3 + fast path vs reference.

Gate identical to phase 2, declared in PHASE2C-KERNEL.md before running:
- Synthetic (real codec layers, seeded random codes/q/exact window):
  cosine(fast, reference) >= 0.999 and relative L2 <= 0.02,
  splits in {1, 4, 8} (28 reported too, the microbench operating point).
- Full model ES/EN: fast vs KVBits-reference top-1 >= 30/32 per language
  and mean KL(reference -> fast) <= 0.01.
Also reports fast vs phase-2 kernel path on the synthetic cases.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase2_correctness import metrics  # noqa: E402
from replica_phase1 import PROMPT_EN, PROMPT_ES, QUESTION_EN, QUESTION_ES, REPEATS  # noqa: E402


def synthetic(codec, cache, dev, lib_path):
    import torch
    import kvbits_sm60
    rows = []
    g = torch.Generator(device="cpu").manual_seed(20261230)
    for layer in (0, 17, 35):
        ly = codec.layers[layer]
        for n_coded in (1, 37, 500):
            t_lo, t_hi = codec.sinks, codec.sinks + n_coded
            with torch.no_grad():
                cache.Zp[0, :t_hi + codec.window] = torch.randint(
                    0, 256, (t_hi + codec.window, codec.r // 2), generator=g,
                    dtype=torch.uint8).to(dev)
                cache.kx[layer, 0] = (torch.randn(cache.kx.shape[2:], generator=g) * 0.5).half().to(dev)
                cache.vx[layer, 0] = (torch.randn(cache.vx.shape[2:], generator=g) * 0.5).half().to(dev)
                q = (torch.randn(codec.H_q, codec.d, generator=g) * 0.7).half().to(dev)
                ref = cache._attend_cpu(layer, 0, q, t_hi)
                old_dec = kvbits_sm60.make_sm60_decoder(codec, cache.max_len, dev, splits=8)
                old = old_dec(q, ly, cache.Zp[0], t_lo, t_hi,
                              cache.kx[layer, 0], cache.vx[layer, 0])
                for splits in (1, 4, 8, 28):
                    fast = kvbits_sm60.FastDecoder(codec, cache.max_len, dev, splits=splits, lib_path=lib_path)
                    got = fast(q, ly, cache.Zp[0], t_lo, t_hi,
                               cache.kx[layer, 0], cache.vx[layer, 0])
                    torch.cuda.synchronize(dev)
                    m = metrics(ref, got)
                    m_old = metrics(old, got)
                    m.update({"layer": layer, "n_coded": n_coded, "splits": splits,
                              "vs_old_cosine": m_old["cosine"],
                              "vs_old_rel_l2": m_old["rel_l2"],
                              "gate": splits in (1, 4, 8),
                              "pass": bool(m["cosine"] >= 0.999 and m["rel_l2"] <= 0.02)})
                    rows.append(m)
                    print(f"[synth] layer={layer} n={n_coded} splits={splits} "
                          f"cos={m['cosine']:.6f} rel_l2={m['rel_l2']:.5f} "
                          f"vs_old_rel={m_old['rel_l2']:.5f} "
                          f"{'PASS' if m['pass'] else 'FAIL'}")
    return rows


def model_arms(args, codec, dev, tok, model):
    import torch
    import kvbits
    import kvbits_sm60
    from transformers import DynamicCache

    def run_arm(ids, mode, teacher_ids=None):
        if mode == "exact":
            cache = DynamicCache()
        else:
            cache = kvbits.KVBitsCache(codec, max_len=args.max_len, dtype=torch.float16)
            if mode == "reference":
                cache.dec = None
            else:
                kvbits_sm60.attach_fast_to_cache(cache, splits=args.splits, lib_path=args.lib)
        steps, generated = [], []
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            for i in range(args.max_new_tokens):
                feed = int(teacher_ids[i]) if teacher_ids is not None else nxt
                generated.append(feed)
                out = model(input_ids=torch.tensor([[feed]], device=dev),
                            past_key_values=cache, use_cache=True)
                steps.append(out.logits[0, -1].float().cpu())
                nxt = int(out.logits[0, -1].argmax())
        return generated, steps

    def compare(a_logits, b_logits):
        top1 = top5 = 0
        max_abs, kl = [], []
        for la, lb in zip(a_logits, b_logits):
            top1 += int(la.argmax() == lb.argmax())
            top5 += int(lb.argmax() in la.topk(5).indices)
            max_abs.append(float((la - lb).abs().max()))
            kl.append(float(torch.nn.functional.kl_div(
                lb.log_softmax(-1), la.softmax(-1), reduction="sum")))
        n = len(a_logits)
        return {"top1_agreement": top1 / n, "argmax_in_top5": top5 / n,
                "logit_max_abs_mean": sum(max_abs) / n,
                "logit_max_abs_max": max(max_abs), "kl_mean": sum(kl) / n}

    out = {}
    for lang, text in [("es", PROMPT_ES * REPEATS + QUESTION_ES),
                       ("en", PROMPT_EN * REPEATS + QUESTION_EN)]:
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        base_ids, base_logits = run_arm(ids, "exact")
        _, ref_logits = run_arm(ids, "reference", teacher_ids=base_ids)
        _, fast_logits = run_arm(ids, "fast", teacher_ids=base_ids)
        fast_ids_free, _ = run_arm(ids, "fast")
        ref_ids_free, _ = run_arm(ids, "reference")
        row = {
            "prompt_tokens": int(ids.shape[1]),
            "fast_vs_reference": compare(ref_logits, fast_logits),
            "fast_vs_exact": compare(base_logits, fast_logits),
            "reference_vs_exact": compare(base_logits, ref_logits),
            "baseline_text": tok.decode(base_ids, skip_special_tokens=True),
            "reference_text_free": tok.decode(ref_ids_free, skip_special_tokens=True),
            "fast_text_free": tok.decode(fast_ids_free, skip_special_tokens=True),
            "fast_free_matches_reference_free": fast_ids_free == ref_ids_free,
        }
        row["pass"] = bool(row["fast_vs_reference"]["top1_agreement"] >= 30 / 32
                           and row["fast_vs_reference"]["kl_mean"] <= 0.01)
        out[lang] = row
        print(f"[{lang}] prompt={row['prompt_tokens']} "
              f"fast-vs-ref top1={row['fast_vs_reference']['top1_agreement']:.3f} "
              f"kl={row['fast_vs_reference']['kl_mean']:.5f} "
              f"fast-vs-exact top1={row['fast_vs_exact']['top1_agreement']:.3f} "
              f"{'PASS' if row['pass'] else 'FAIL'}")
        print(f"[{lang}] fast free: {row['fast_text_free']!r}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3-4B")
    ap.add_argument("--codec", default="codec/kvbits_qwen3-4b_sector1536_r4096_folded.pt")
    ap.add_argument("--kvbits-src", default="$KVBITS_SRC")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--splits", type=int, default=28)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--lib", default="./libkvbits_sm60_v3.so")
    ap.add_argument("--out", default="phase2c_correctness_result.json")
    args = ap.parse_args()

    sys.path.insert(0, os.path.expanduser(args.kvbits_src))
    import torch
    import kvbits
    import kvbits_sm60
    kvbits_sm60.install_shims()

    dev = torch.device(args.device)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    print(f"{dev}: {torch.cuda.get_device_name(dev)} free={free_b/2**30:.2f} GiB "
          f"total={total_b/2**30:.2f} GiB")
    need = 2.0 if args.synthetic_only else 11.0
    if free_b < need * 2**30:
        print(f"ERROR: only {free_b/2**30:.2f} GiB free, need >= {need} GiB "
              "(404 resident?)", file=sys.stderr)
        return 2

    kvbits.register_attention()
    codec = kvbits.Codec.load(args.codec, device=dev)
    cache = kvbits.KVBitsCache(codec, max_len=args.max_len, dtype=torch.float16)
    results = {"lib": args.lib, "gpu": torch.cuda.get_device_name(dev), "splits_model": args.splits}
    results["synthetic"] = synthetic(codec, cache, dev, args.lib)
    gate_rows = [r for r in results["synthetic"] if r["gate"]]
    results["synthetic_pass"] = all(r["pass"] for r in gate_rows)
    print(f"synthetic gate: {'PASS' if results['synthetic_pass'] else 'FAIL'} "
          f"({sum(r['pass'] for r in gate_rows)}/{len(gate_rows)} gate cases)")
    if not args.synthetic_only:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float16, attn_implementation="kvbits").to(dev).eval()
        results["model"] = model_arms(args, codec, dev, tok, model)
        results["model_pass"] = all(r["pass"] for r in results["model"].values())
        results["vram_peak_allocated_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
        print(f"model gate: {'PASS' if results['model_pass'] else 'FAIL'}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")
    ok = results["synthetic_pass"] and results.get("model_pass", True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
