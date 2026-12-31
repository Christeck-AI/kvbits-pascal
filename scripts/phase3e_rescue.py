#!/usr/bin/env python3
"""Phase 3e: rescue levers for r=1024 codec, one variable at a time.

Baseline = phase3d_build_codec.py semantics (Sq metric K, identity V,
shared int4 code, PCA+alternating LS, held seqs 4 ES / 5 EN).
Levers: --wo (V metric sum_g Wo_g^T Wo_g per kv head), --mu (subtract
R_pos mu from K first-64 NEOX-RoPE dims, theta=1e7 as q4e ROPE_BASE),
--layer-weights auto (objective alpha_l from phase3d per-layer attn err,
alpha=(err/mean)^2 clip[0.5,3], geomean-normalized; block scaled sqrt(alpha),
total r fixed), --extra-dump prefix (more calibration seqs, all train).
Eval: attn proxy per held seq (ES/EN separately), 128 queries/layer/seq,
dense causal window 2048, same sampling as phase3d (rng seed 0).
Rescue threshold declared before running (2026-12-30): combined r=1024
cos>=0.970 and err<=0.22 ES+EN, each language cos>=0.965.
"""
import argparse, json, pathlib, time
import numpy as np
import torch

LAYERS = list(range(3, 40, 4))
STEP = 0.335
ROPE_THETA = 1e7
# phase3d r1024 per-layer attn_out_rel_err_mean (codec_qwen4_r1024.pt.json)
BASE_ERR = {3: .2443, 7: .2611, 11: .2171, 15: .2111, 19: .2482,
            23: .1927, 27: .2575, 31: .3398, 35: .5113, 39: .2052}

def load_prefix(pre, seq_offset, split_map):
    meta = []
    for c in (0, 1):
        for line in pathlib.Path(f"{pre}_c{c}.meta.jsonl").read_text(encoding="utf-8").splitlines():
            meta.append(json.loads(line))
    seqs = sorted(set(m["seq"] for m in meta))
    rows = {s: sum(m["rows"] for m in meta if m["seq"] == s and m["il"] == 3 and m["card"] == 0) for s in seqs}
    qrows = {s: sum(m["q_rows"] for m in meta if m["seq"] == s and m["il"] == 3 and m["card"] == 0) for s in seqs}
    total, qtotal = sum(rows.values()), sum(qrows.values())
    data = {}
    for il in LAYERS:
        K = np.empty((total, 512), dtype=np.float16); V = np.empty_like(K)
        for c in (0, 1):
            k = np.fromfile(f"{pre}_L{il:02d}_c{c}_k.f16", dtype=np.float16).reshape(-1, 256)
            v = np.fromfile(f"{pre}_L{il:02d}_c{c}_v.f16", dtype=np.float16).reshape(-1, 256)
            assert len(k) == total and len(v) == total, (pre, il, c, len(k), total)
            K[:, c*256:(c+1)*256] = k; V[:, c*256:(c+1)*256] = v
        Q = np.empty((qtotal, 16, 256), dtype=np.float16)
        for c in (0, 1):
            q = np.fromfile(f"{pre}_L{il:02d}_c{c}_q.f16", dtype=np.float16).reshape(-1, 8, 256)
            assert len(q) == qtotal, (pre, il, c, len(q), qtotal)
            Q[:, c*8:(c+1)*8] = q
        data[il] = (K, V, Q)
    bounds = []
    a = qa = 0
    for s in seqs:
        lang, split = split_map[s]
        bounds.append({"id": seq_offset + s, "lang": lang, "split": split,
                       "start": a, "end": a + rows[s], "qstart": qa, "qend": qa + qrows[s]})
        a += rows[s]; qa += qrows[s]
    return data, bounds

def merge(parts):
    data = {}
    for il in LAYERS:
        data[il] = tuple(np.concatenate([p[0][il][i] for p in parts], axis=0) for i in range(3))
    bounds, off, qoff = [], 0, 0
    for _, bnds in parts:
        for b in bnds:
            n, qn = b["end"] - b["start"], b["qend"] - b["qstart"]
            bounds.append({**b, "start": off, "end": off + n, "qstart": qoff, "qend": qoff + qn})
            off += n; qoff += qn
    return data, bounds

def rope_rot(x64, pos, inverse=False):
    """NEOX RoPE on 64 dims: pairs (i, i+32), freq theta^(-2i/64). x64 [N,64]."""
    i = np.arange(32, dtype=np.float64)
    ang = pos[:, None].astype(np.float64) * (ROPE_THETA ** (-2.0 * i / 64.0))[None]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    if inverse: sin = -sin
    a, b = x64[:, :32], x64[:, 32:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="dump/calib")
    ap.add_argument("--extra-dump", default=None, help="prefix; its seqs are ES,EN,ES,EN train")
    ap.add_argument("--extra-dump2", default=None, help="second extra prefix, ES,EN,ES,EN train (phase4c)")
    ap.add_argument("--r", type=int, default=1024)
    ap.add_argument("--wo", action="store_true")
    ap.add_argument("--wo-file", default="wo_qwen4.npz")
    ap.add_argument("--mu", action="store_true")
    ap.add_argument("--layer-weights", action="store_true")
    ap.add_argument("--alpha-from", default=None, help="metrics json; alpha from its per-layer attn err (implies layer weights)")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-codec", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    split_map = {0: ("es", "train"), 1: ("en", "train"), 2: ("es", "train"),
                 3: ("en", "train"), 4: ("es", "held"), 5: ("en", "held")}
    parts = [load_prefix(args.dump, 0, split_map)]
    if args.extra_dump:
        extra_map = {0: ("es", "train"), 1: ("en", "train"), 2: ("es", "train"), 3: ("en", "train")}
        parts.append(load_prefix(args.extra_dump, 100, extra_map))
    if args.extra_dump2:
        extra_map = {0: ("es", "train"), 1: ("en", "train"), 2: ("es", "train"), 3: ("en", "train")}
        parts.append(load_prefix(args.extra_dump2, 200, extra_map))
    data, bounds = merge(parts)
    train_b = [b for b in bounds if b["split"] == "train"]
    held_b = [b for b in bounds if b["split"] == "held"]
    tr = np.concatenate([np.arange(b["start"], b["end"]) for b in train_b])
    pos_all = np.concatenate([np.arange(b["end"] - b["start"]) for b in bounds])
    print("bounds", bounds, "train", len(tr), flush=True)

    wo = np.load(args.wo_file) if args.wo else None
    if args.layer_weights or args.alpha_from:
        base_err = BASE_ERR
        if args.alpha_from:
            m = json.loads(pathlib.Path(args.alpha_from).read_text(encoding="utf-8"))
            base_err = {il: float(np.mean([m["per_layer"][str(il)][lg]["attn_out_rel_err_mean"] for lg in ("es", "en")])) for il in LAYERS}
            print("alpha base err from", args.alpha_from, base_err, flush=True)
        mean_err = float(np.mean(list(base_err.values())))
        alpha = {il: float(np.clip((base_err[il] / mean_err) ** 2, 0.5, 3.0)) for il in LAYERS}
        g = float(np.exp(np.mean(np.log(list(alpha.values())))))
        alpha = {il: a / g for il, a in alpha.items()}
    else:
        alpha = {il: 1.0 for il in LAYERS}
    print("alpha", alpha, flush=True)

    Xs, centres, W_half, W_invhalf, mus = {}, {}, {}, {}, {}
    for il in LAYERS:
        K, V, Q = data[il]
        x = np.concatenate([K, V], axis=1).astype(np.float32)
        if args.mu:
            mu = np.zeros((2, 64), dtype=np.float32)
            for h in range(2):
                kh = x[tr, h*256:h*256+64]
                mu[h] = rope_rot(kh, pos_all[tr], inverse=True).mean(0)
            mus[il] = mu
            for h in range(2):
                x[:, h*256:h*256+64] -= rope_rot(np.tile(mu[h], (len(x), 1)), pos_all)
            print(il, "mu norms", [round(float(np.linalg.norm(mu[h])), 3) for h in range(2)],
                  "k64 train rms", round(float(np.sqrt((x[tr, :64] ** 2).mean())), 4), flush=True)
        c = x[tr].mean(0); centres[il] = c
        qtr = np.concatenate([np.arange(b["qstart"], min(b["qend"], b["qstart"] + (b["end"] - b["start"])))
                              for b in train_b])
        A = np.eye(1024, dtype=np.float32)
        for h in range(2):
            q = Q[qtr][:, h*8:(h+1)*8].astype(np.float32).reshape(-1, 256)
            Sq = (q.T @ q) / len(q); Sq *= 256.0 / max(np.trace(Sq), 1e-12)
            A[h*256:(h+1)*256, h*256:(h+1)*256] = Sq + 1e-3 * np.eye(256, dtype=np.float32)
            if args.wo:
                W = wo[f"wo_L{il}"]  # [2048, 4096]
                Av = np.zeros((256, 256), dtype=np.float64)
                for ghead in range(8):
                    Wg = W[:, (h*8+ghead)*256:(h*8+ghead+1)*256].astype(np.float64)
                    Av += Wg.T @ Wg
                Av *= 256.0 / max(np.trace(Av), 1e-12)
                A[512+h*256:512+(h+1)*256, 512+h*256:512+(h+1)*256] = \
                    Av.astype(np.float32) + 1e-3 * np.eye(256, dtype=np.float32)
        evals, evecs = np.linalg.eigh(A)
        evals = np.clip(evals, 1e-6, None)
        Wh = (evecs * np.sqrt(evals)) @ evecs.T
        Wih = (evecs / np.sqrt(evals)) @ evecs.T
        W_half[il], W_invhalf[il] = Wh.astype(np.float32), Wih.astype(np.float32)
        Xs[il] = ((x - c) @ Wh) * np.sqrt(alpha[il])
    Y = np.concatenate([Xs[il] for il in LAYERS], axis=1).astype(np.float32)
    dev = args.device
    Ytr = torch.from_numpy(Y[tr]).to(dev)
    print("Y", Y.shape, "prep secs", round(time.time() - t0, 1), flush=True)

    r = args.r
    gen = torch.Generator(device=dev).manual_seed(0)
    Omega = torch.randn(Ytr.shape[1], r + 32, generator=gen, device=dev)
    Qb, _ = torch.linalg.qr(torch.cat([Ytr[i:i+16384] @ Omega for i in range(0, len(Ytr), 16384)]))
    for _ in range(2):
        QtY = sum(Ytr[i:i+16384].T @ Qb[i:i+16384] for i in range(0, len(Ytr), 16384))
        Qb, _ = torch.linalg.qr(torch.cat([Ytr[i:i+16384] @ QtY for i in range(0, len(Ytr), 16384)]))
    B = sum(Qb[i:i+16384].T @ Ytr[i:i+16384] for i in range(0, len(Ytr), 16384))
    Ub, S, Vt = torch.linalg.svd(B, full_matrices=False)
    P = Vt[:r].T.contiguous()
    pca_frac = float((S[:r] ** 2).sum() / (Ytr ** 2).sum())
    print("pca var frac", pca_frac, flush=True)

    def quantize(u, step):
        return 2 * torch.floor(u / step + 8).clamp(0, 15) - 15

    def mm_rows(A, B, chunk=16384):
        return torch.cat([A[i:i+chunk] @ B for i in range(0, len(A), chunk)])
    def rel_chunked(Z, D):
        num = den = 0.0
        for i in range(0, len(Ytr), 16384):
            diff = Ytr[i:i+16384] - Z[i:i+16384] @ D
            num += float((diff ** 2).sum()); den += float((Ytr[i:i+16384] ** 2).sum())
        return (num / den) ** 0.5
    E, step, D = P.clone(), None, None
    for it in range(args.iters):
        U = mm_rows(Ytr, E)
        if step is None: step = STEP * U.std(0).clamp_min(1e-12)
        Z = quantize(U, step)
        G = Z.T @ Z + 1e-3 * len(Z) * torch.eye(r, device=dev)
        D = torch.linalg.solve(G, sum(Z[i:i+16384].T @ Ytr[i:i+16384] for i in range(0, len(Z), 16384)))
        rel = rel_chunked(Z, D)
        print(f"iter {it} train rel {rel:.4f} at_limit {float((Z.abs() == 15).float().mean()):.4f} "
              f"secs {round(time.time()-t0,1)}", flush=True)
        DDt = D @ D.T + 1e-3 * torch.eye(r, device=dev)
        E_new = D.T @ torch.linalg.solve(DDt, torch.eye(r, device=dev))
        scale = U.std(0) / mm_rows(Ytr, E_new).std(0).clamp_min(1e-12)
        E = E_new * scale
    E_np, D_np = E.cpu().numpy(), D.cpu().numpy()

    # reconstruct held seqs in original space per layer
    def recon(il, li, idx):
        Yx = torch.from_numpy(Y[idx]).to(dev)
        Yhat = (quantize(Yx @ E, step) @ D).cpu().numpy()
        xh = (Yhat[:, li*1024:(li+1)*1024] / np.sqrt(alpha[il])) @ W_invhalf[il] + centres[il]
        if args.mu:
            for h in range(2):
                xh[:, h*256:h*256+64] += rope_rot(np.tile(mus[il][h], (len(idx), 1)), pos_all[idx])
        return xh.astype(np.float32)

    rng = np.random.default_rng(0)
    per_layer, per_lang = {}, {}
    for b in held_b:
        idx = np.arange(b["start"], b["end"]); n = len(idx)
        lang_errs, lang_coss = [], []
        for li, il in enumerate(LAYERS):
            K, V, Q = data[il]
            x = np.concatenate([K, V], axis=1).astype(np.float32)[idx]
            xh = recon(il, li, idx)
            rel_k = float(np.linalg.norm(x[:, :512] - xh[:, :512]) / np.linalg.norm(x[:, :512]))
            rel_v = float(np.linalg.norm(x[:, 512:] - xh[:, 512:]) / np.linalg.norm(x[:, 512:]))
            pos = rng.choice(np.arange(2048, min(n, 4096)), size=min(128, n - 2048), replace=False)
            errs, coss = [], []
            for h in range(2):
                q = torch.from_numpy(Q[b["qstart"] + pos][:, h*8:(h+1)*8].astype(np.float32))  # [P,8,256]
                win = torch.from_numpy(np.stack([np.arange(p - 2048, p + 1) for p in pos]))  # [P,W]
                for s0 in range(0, len(pos), 16):
                    w = win[s0:s0+16].numpy()
                    ke = torch.from_numpy(x[w][:, :, h*256:(h+1)*256])
                    kr = torch.from_numpy(xh[w][:, :, h*256:(h+1)*256])
                    ve = torch.from_numpy(x[w][:, :, 512+h*256:512+(h+1)*256])
                    vr = torch.from_numpy(xh[w][:, :, 512+h*256:512+(h+1)*256])
                    qq = q[s0:s0+16] / 16.0
                    pe = torch.softmax(torch.einsum("pgd,pwd->pgw", qq, ke), dim=-1)
                    pr = torch.softmax(torch.einsum("pgd,pwd->pgw", qq, kr), dim=-1)
                    oe = torch.einsum("pgw,pwd->pgd", pe, ve)
                    orr = torch.einsum("pgw,pwd->pgd", pr, vr)
                    errs += (torch.linalg.norm(oe - orr, dim=-1) /
                             torch.linalg.norm(oe, dim=-1).clamp_min(1e-9)).flatten().tolist()
                    coss += (torch.nn.functional.cosine_similarity(oe, orr, dim=-1)).flatten().tolist()
            e, co = float(np.mean(errs)), float(np.mean(coss))
            per_layer.setdefault(str(il), {})[b["lang"]] = {
                "rel_k": rel_k, "rel_v": rel_v, "attn_out_rel_err_mean": e, "attn_out_cos_mean": co}
            lang_errs.append(e); lang_coss.append(co)
            print(b["lang"], il, round(rel_k, 4), round(rel_v, 4), round(e, 4), round(co, 4), flush=True)
        per_lang[b["lang"]] = {"attn_out_rel_err_mean": float(np.mean(lang_errs)),
                               "attn_out_cos_mean": float(np.mean(lang_coss)),
                               "held_tokens": int(n)}
    metrics = {"r": r, "levers": {"wo": args.wo, "mu": args.mu,
               "layer_weights": bool(args.layer_weights or args.alpha_from), "alpha_from": args.alpha_from, "extra_dump": bool(args.extra_dump)},
               "alpha": {str(k): v for k, v in alpha.items()},
               "train_tokens": int(len(tr)), "pca_var_frac": pca_frac,
               "per_lang": per_lang, "per_layer": per_layer,
               "attn_out_rel_err_mean": float(np.mean([v["attn_out_rel_err_mean"] for v in per_lang.values()])),
               "attn_out_cos_mean": float(np.mean([v["attn_out_cos_mean"] for v in per_lang.values()])),
               "code_bytes_per_token": r // 2, "secs": round(time.time() - t0, 1)}
    pathlib.Path(args.out).write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("r", "levers", "train_tokens", "per_lang",
          "attn_out_rel_err_mean", "attn_out_cos_mean", "secs")}, indent=1), flush=True)
    if args.save_codec:
        codec = {"r": r, "levels": 16, "step": step.cpu(), "layers": LAYERS,
                 "levers": metrics["levers"], "alpha": alpha,
                 "centre": {il: torch.from_numpy(centres[il]) for il in LAYERS},
                 "mu": {il: torch.from_numpy(mus[il]) for il in LAYERS} if args.mu else None,
                 "E": {}, "D": {}}
        for li, il in enumerate(LAYERS):
            sl = slice(li*1024, (li+1)*1024)
            codec["E"][il] = torch.from_numpy((np.sqrt(alpha[il]) * W_half[il] @ E_np[sl]).astype(np.float16))
            codec["D"][il] = torch.from_numpy((D_np[:, sl] / np.sqrt(alpha[il]) @ W_invhalf[il]).astype(np.float16))
        torch.save(codec, args.save_codec)
        print("codec saved", args.save_codec, pathlib.Path(args.save_codec).stat().st_size)

if __name__ == "__main__":
    main()
