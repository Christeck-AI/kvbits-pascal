#!/usr/bin/env python3
"""KVBits-Pascal phase 1 replica: Qwen3-4B + pretrained folded codec on one P100 (sm_60).

Route (read from kvbits-src, 2026-12-30):
- kvbits.Codec.load(<folded .pt>, device) + kvbits.register_attention() +
  AutoModelForCausalLM(attn_implementation="kvbits") + kvbits.KVBitsCache(codec, max_len=...)
  is the upstream drop-in path (kvbits/cache.py, README Quick Start).
- On Pascal that path cannot use either fast decoder: the fused CUDA online
  kernel is gated to major>=8 (decode_kernel._load_online_cuda returns None
  for sm_60) and the two-pass decoder launches Triton kernels (no sm_60).
  So this script forces the reference PyTorch attention that upstream ships
  for CPU tests: after constructing KVBitsCache it sets cache.dec = None,
  which makes KVBitsCache.attend() take _attend_cpu() -- pure torch ops over
  the folded WK/WV matrices, on whatever device the tensors live (cuda:0).
  Encoding (encode_layer_into / quantize_pack) is already pure torch.
  This measures codec correctness on Pascal, NOT decode speed. Speed is
  phase 2 (online_sm60.cu wired into Decoder).
- Compressed tokens are only attended once position >= sinks+window
  (4+128=132); shorter prompts run exact-only and would prove nothing.
  Prompts here are padded with real text to several hundred tokens.

dtype: default fp16, not bf16. GP100 has no bf16 datapath; torch bf16 on
sm_60 falls back or errors per-op, while fp16 is native. Both arms (exact
baseline and KVBits) use the same dtype, and the codec itself is fp16, so
the comparison is fair. --dtype bf16 is kept for completeness.

Safety: refuses to start unless the chosen GPU has >= --min-free-gib free.
It never kills or signals other processes. If the 404 Engine still holds
~15.2 GiB per card, this exits with a clear message.

Usage on the test machine (after the operator frees one P100):
  cd .
  PYTHONPATH=$KVBITS_SRC venv/bin/python replica_phase1.py \
      --model models/Qwen3-4B \
      --codec codec/kvbits_qwen3-4b_sector1536_r4096_folded.pt \
      --device cuda:0 --out replica_phase1_result.json

Dry run (no GPU model load; file + geometry checks only):
  PYTHONPATH=$KVBITS_SRC venv/bin/python replica_phase1.py --dry-run
  ... --dry-run --check-codec-cpu   # also torch.load the codec on CPU and print shapes
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Expected Qwen3-4B geometry (models/Qwen3-4B/config.json, read 2026-12-30)
EXPECTED = {
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 2560,
    "vocab_size": 151936,
}
# Expected folded codec geometry (filename sector1536_r4096 + README train cmd)
CODEC_EXPECTED = {"r": 4096, "r_layer": 1536, "g": 256, "levels": 16,
                  "H_kv": 8, "H_q": 32, "d": 128, "sinks": 4, "window": 128}

PROMPT_ES = (
    "Explica con detalle, en español claro, cómo funciona la memoria caché de "
    "claves y valores en un modelo de lenguaje tipo transformer, por qué crece "
    "linealmente con la longitud del contexto, qué papel juegan las cabezas de "
    "atención agrupadas, y qué compromisos aparecen cuando esa memoria se "
    "comprime con un código compartido de pocos bits por token en lugar de "
    "guardar cada clave y cada valor en precisión completa. "
)
PROMPT_EN = (
    "Explain in clear English how the key-value cache in a transformer language "
    "model works, why it grows linearly with context length, what role grouped "
    "query attention plays in its size, and what trade-offs appear when that "
    "cache is compressed into a shared low-bit code per token instead of storing "
    "every key and value at full precision. "
)
# Repeated to push the prompt well past sinks+window=132 so decode steps must
# attend to compressed codes, not only to the exact recent window.
REPEATS = 6
QUESTION_ES = "\n\nPregunta final: en una frase, ¿cuál es la ventaja principal de comprimir la caché KV?\nRespuesta:"
QUESTION_EN = "\n\nFinal question: in one sentence, what is the main advantage of compressing the KV cache?\nAnswer:"


def fail(msg: str) -> "SystemExit":
    print(f"ERROR: {msg}", file=sys.stderr)
    return SystemExit(2)


def geometry_report() -> dict:
    L = EXPECTED["num_hidden_layers"]; Hkv = EXPECTED["num_key_value_heads"]; d = EXPECTED["head_dim"]
    exact_b_per_tok = L * Hkv * d * 2 * 2  # K and V, fp16/bf16
    code_b_per_tok = CODEC_EXPECTED["r"] // 2  # int4 packed, 2 vars/byte
    exact_window_b = L * Hkv * (CODEC_EXPECTED["sinks"] + CODEC_EXPECTED["window"]) * d * 2 * 2
    return {
        "exact_kv_bytes_per_token": exact_b_per_tok,
        "kvbits_code_bytes_per_token": code_b_per_tok,
        "ratio_codes_only": exact_b_per_tok / code_b_per_tok,
        "exact_sinks_window_bytes_fixed": exact_window_b,
        "note": "KVBits total at seq S = S*2048 + fixed exact sinks/window; "
                "exact total = S*147456. Codec weights themselves ~454 MB on GPU.",
    }


def dry_run(args) -> int:
    print("== dry-run: no model load, no GPU allocation ==")
    cfg_path = os.path.join(args.model, "config.json")
    if not os.path.isfile(cfg_path):
        raise fail(f"model config not found: {cfg_path}")
    with open(cfg_path) as f:
        cfg = json.load(f)
    for k, v in EXPECTED.items():
        got = cfg.get(k)
        status = "OK" if got == v else "MISMATCH"
        print(f"  config {k}={got} expected={v} [{status}]")
        if got != v:
            raise fail(f"geometry mismatch on {k}")
    for name in os.listdir(args.model):
        if name.endswith(".safetensors"):
            print(f"  shard {name}: {os.path.getsize(os.path.join(args.model, name))} bytes")
    if not os.path.isfile(args.codec):
        raise fail(f"codec not found: {args.codec}")
    print(f"  codec {args.codec}: {os.path.getsize(args.codec)} bytes")
    print(json.dumps(geometry_report(), indent=2))
    if args.check_codec_cpu:
        # Loads upstream codec code + torch.load(weights_only=False) via Codec.load.
        # Only run on a codec file whose provenance you trust.
        sys.path.insert(0, os.path.expanduser(args.kvbits_src))
        import torch  # noqa: F401  (venv torch)
        import kvbits
        codec = kvbits.Codec.load(args.codec, device="cpu")
        got = {"r": codec.r, "r_layer": codec.r_layer, "g": codec.g, "levels": codec.levels,
               "H_kv": codec.H_kv, "H_q": codec.H_q, "d": codec.d,
               "sinks": codec.sinks, "window": codec.window,
               "num_layers": codec.num_layers, "theta": codec.theta, "cyclic": codec.cyclic}
        print("codec geometry:", json.dumps(got, indent=2))
        for k, v in CODEC_EXPECTED.items():
            if got[k] != v:
                raise fail(f"codec geometry mismatch {k}: got {got[k]} expected {v}")
        if codec.num_layers != EXPECTED["num_hidden_layers"]:
            raise fail("codec layer count != model layers")
        print(f"  layer0 WK {tuple(codec.layers[0].WK.shape)} {codec.layers[0].WK.dtype} "
              f"WV {tuple(codec.layers[0].WV.shape)} E_f[0] {tuple(codec.E_f[0].shape)} "
              f"e_bias {tuple(codec.e_bias.shape)}")
        print("codec CPU check: PASS")
    print("dry-run: PASS (GPU replica not run)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/Qwen3-4B")
    ap.add_argument("--codec", default="codec/kvbits_qwen3-4b_sector1536_r4096_folded.pt")
    ap.add_argument("--kvbits-src", default="$KVBITS_SRC")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--min-free-gib", type=float, default=11.0,
                    help="refuse to start below this much free VRAM (model ~8.0GB + codec ~0.45GB + activations)")
    ap.add_argument("--out", default="replica_phase1_result.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-codec-cpu", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args)

    sys.path.insert(0, os.path.expanduser(args.kvbits_src))
    import torch

    # Pascal compat shim (2026-12-30, measured on test-machine): upstream cache.py:242
    # calls torch.mm(..., out_dtype=torch.float32), an kwarg torch 2.5.1
    # (last cu121/sm_60 line) does not have. Emulate it in OUR process only,
    # without touching kvbits-src: convert inputs to out_dtype (exact for
    # fp16->fp32) and accumulate there, which is what out_dtype requests.
    _orig_mm, _orig_bmm = torch.mm, torch.bmm

    def _mm_out_dtype(a, b, *args, out_dtype=None, **kwargs):
        if out_dtype is None:
            return _orig_mm(a, b, *args, **kwargs)
        return _orig_mm(a.to(out_dtype), b.to(out_dtype), *args, **kwargs)

    def _bmm_out_dtype(a, b, *args, out_dtype=None, **kwargs):
        if out_dtype is None:
            return _orig_bmm(a, b, *args, **kwargs)
        return _orig_bmm(a.to(out_dtype), b.to(out_dtype), *args, **kwargs)

    torch.mm, torch.bmm = _mm_out_dtype, _bmm_out_dtype
    print("shim: torch.mm/bmm out_dtype emulated for torch 2.5.1 (upstream cache.py:242)")

    import kvbits
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if not torch.cuda.is_available():
        raise fail("CUDA not available")
    dev = torch.device(args.device)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    print(f"{dev}: {torch.cuda.get_device_name(dev)} free={free_b/2**30:.2f} GiB total={total_b/2**30:.2f} GiB")
    if free_b < args.min_free_gib * 2**30:
        raise fail(
            f"only {free_b/2**30:.2f} GiB free on {dev}, need >= {args.min_free_gib} GiB. "
            "Another process (e.g. 404 Engine) is probably resident. "
            "This script will not kill it; free one P100 first, with the operator's confirmation.")
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16

    kvbits.register_attention()
    codec = kvbits.Codec.load(args.codec, device=dev)
    print(f"codec: layers={codec.num_layers} r={codec.r} r_layer={codec.r_layer} g={codec.g} "
          f"H_kv={codec.H_kv} H_q={codec.H_q} d={codec.d} sinks={codec.sinks} window={codec.window}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="kvbits").to(dev).eval()
    print(f"model loaded: dtype={args.dtype} vram_allocated={torch.cuda.memory_allocated(dev)/2**30:.2f} GiB")

    def run_arm(ids, use_kvbits: bool, teacher_ids=None):
        """Greedy decode; if teacher_ids given, feed those tokens instead of own picks
        (teacher forcing so both arms see identical inputs and logits are comparable)."""
        if use_kvbits:
            cache = kvbits.KVBitsCache(codec, max_len=args.max_len, dtype=dtype)
            cache.dec = None  # Pascal: reference PyTorch attend (_attend_cpu), no Triton/sm_80 kernel
        else:
            cache = DynamicCache()
        steps_logits, generated = [], []
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax())
            for i in range(args.max_new_tokens):
                feed = int(teacher_ids[i]) if teacher_ids is not None else nxt
                generated.append(feed)
                out = model(input_ids=torch.tensor([[feed]], device=dev),
                            past_key_values=cache, use_cache=True)
                steps_logits.append(out.logits[0, -1].float().cpu())
                nxt = int(out.logits[0, -1].argmax())
        return generated, steps_logits, cache

    results = {"device": str(dev), "gpu": torch.cuda.get_device_name(dev),
               "dtype": args.dtype, "geometry": geometry_report(), "prompts": {}}
    for lang, text in [("es", PROMPT_ES * REPEATS + QUESTION_ES),
                       ("en", PROMPT_EN * REPEATS + QUESTION_EN)]:
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        n_prompt = ids.shape[1]
        assert n_prompt > codec.sinks + codec.window, "prompt must exceed exact window"
        base_ids, base_logits, _ = run_arm(ids, use_kvbits=False)
        kv_ids_tf, kv_logits, kv_cache = run_arm(ids, use_kvbits=True, teacher_ids=base_ids)
        kv_ids_free, _, _ = run_arm(ids, use_kvbits=True)
        top1 = top5 = 0; max_abs = []; kl = []
        for lb, lk in zip(base_logits, kv_logits):
            top1 += int(lb.argmax() == lk.argmax())
            top5 += int(lk.argmax() in lb.topk(5).indices)
            max_abs.append(float((lb - lk).abs().max()))
            kl.append(float(torch.nn.functional.kl_div(
                lk.log_softmax(-1), lb.softmax(-1), reduction="sum")))
        row = {
            "prompt_tokens": n_prompt,
            "decode_steps_compared": len(base_logits),
            "top1_agreement": top1 / len(base_logits),
            "kvbits_argmax_in_baseline_top5": top5 / len(base_logits),
            "logit_max_abs_mean": sum(max_abs) / len(max_abs),
            "logit_max_abs_max": max(max_abs),
            "kl_baseline_to_kvbits_mean": sum(kl) / len(kl),
            "baseline_text": tok.decode(base_ids, skip_special_tokens=True),
            "kvbits_text_free_running": tok.decode(kv_ids_free, skip_special_tokens=True),
            "free_running_ids_match": kv_ids_free == base_ids,
            "kvbits_codes_bytes": int(kv_cache.Zp.numel()),
            "kvbits_exact_window_bytes": int(kv_cache.kx.numel() * 2 + kv_cache.vx.numel() * 2),
            "exact_kv_bytes_at_prompt_plus_gen": (n_prompt + args.max_new_tokens)
                * geometry_report()["exact_kv_bytes_per_token"],
        }
        results["prompts"][lang] = row
        print(f"[{lang}] prompt={n_prompt} tok top1={row['top1_agreement']:.3f} "
              f"top5={row['kvbits_argmax_in_baseline_top5']:.3f} "
              f"max|dlogit| mean={row['logit_max_abs_mean']:.4f} max={row['logit_max_abs_max']:.4f} "
              f"KL={row['kl_baseline_to_kvbits_mean']:.5f} free_match={row['free_running_ids_match']}")
        print(f"[{lang}] baseline: {row['baseline_text']!r}")
        print(f"[{lang}] kvbits  : {row['kvbits_text_free_running']!r}")

    results["vram_peak_allocated_gib"] = torch.cuda.max_memory_allocated(dev) / 2**30
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}; peak vram allocated {results['vram_peak_allocated_gib']:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
