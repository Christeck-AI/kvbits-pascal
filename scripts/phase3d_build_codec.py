#!/usr/bin/env python3
"""Route D codec by reconstruction for Qwen4 QSA layers, r parametrized.

Input dump prefix: {pre}_L{il}_c{card}_{q,k,v}.f16 + {pre}_c{card}.meta.jsonl
Layers il in 3,7,...,39 (10), card c = KV head c, Q heads c*8..c*8+7.
Per layer x = [K(512), V(512)] (2 kv heads x 256). Shared int4 code z (r vars,
levels=16, grid step 0.335*std) across layers, upstream Pair semantics:
z = quantize(sum_l (x_l-c_l) E_l), xhat_l = c_l + z D_l.
Whitening: K metric Sq (query 2nd moment per kv head), V metric identity
(W_O dequant pending; declared). PCA init on whitened concat, LS decoder
refit + encoder refit alternating (quantization-aware), heldout = seqs 4,5.
Outputs codec .pt + JSON metrics incl. attention-output proxy on heldout.
"""
import argparse, json, math, pathlib, time
import numpy as np
import torch

LAYERS = list(range(3, 40, 4))
STEP = 0.335  # UNIFORM_STEP[16] upstream

def load_dump(pre):
    meta = []
    for c in (0, 1):
        for line in pathlib.Path(f"{pre}_c{c}.meta.jsonl").read_text(encoding="utf-8").splitlines():
            meta.append(json.loads(line))
    seqs = sorted(set(m["seq"] for m in meta))
    # rows per seq from layer 3 card 0
    rows = {s: sum(m["rows"] for m in meta if m["seq"] == s and m["il"] == 3 and m["card"] == 0) for s in seqs}
    qrows = {s: sum(m["q_rows"] for m in meta if m["seq"] == s and m["il"] == 3 and m["card"] == 0) for s in seqs}
    print("seqs", seqs, "rows", rows, "qrows", qrows, flush=True)
    data = {}
    for il in LAYERS:
        K = np.empty((sum(rows.values()), 512), dtype=np.float16)
        V = np.empty_like(K)
        off = 0
        for s in seqs:
            n = rows[s]
            for c in (0, 1):
                # files are append-ordered by seq/chunk; slice by cumulative rows per card
                pass
            off += n
        # simpler: whole-file read, rows concatenated in seq order (driver is sequential)
        for c in (0, 1):
            k = np.fromfile(f"{pre}_L{il:02d}_c{c}_k.f16", dtype=np.float16).reshape(-1, 256)
            v = np.fromfile(f"{pre}_L{il:02d}_c{c}_v.f16", dtype=np.float16).reshape(-1, 256)
            assert len(k) == sum(rows.values()), (il, c, len(k), rows)
            K[:, c * 256:(c + 1) * 256] = k
            V[:, c * 256:(c + 1) * 256] = v
        Q = np.empty((sum(qrows.values()), 16, 256), dtype=np.float16)
        for c in (0, 1):
            q = np.fromfile(f"{pre}_L{il:02d}_c{c}_q.f16", dtype=np.float16).reshape(-1, 8, 256)
            assert len(q) == sum(qrows.values()), (il, c, len(q), qrows)
            Q[:, c * 8:(c + 1) * 8] = q
        data[il] = (K, V, Q)
    bounds, a = {}, 0
    for s in seqs:
        bounds[s] = (a, a + rows[s]); a += rows[s]
    qbounds, a = {}, 0
    for s in seqs:
        qbounds[s] = (a, a + qrows[s]); a += qrows[s]
    return data, bounds, qbounds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--r", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    t0 = time.time()
    data, bounds, qbounds = load_dump(args.dump)
    train_seqs = [s for s in bounds if s < 4]
    held_seqs = [s for s in bounds if s >= 4]
    tr = np.concatenate([np.arange(*bounds[s]) for s in train_seqs])
    he = np.concatenate([np.arange(*bounds[s]) for s in held_seqs])
    print(f"train {len(tr)} held {len(he)} dev {dev}", flush=True)

    # per-layer centred x, whitening sqrt/invsqrt (K: Sq metric, V: identity)
    Xs, centres, W_half, W_invhalf = {}, {}, {}, {}
    for il in LAYERS:
        K, V, Q = data[il]
        x = np.concatenate([K, V], axis=1).astype(np.float32)
        c = x[tr].mean(0)
        centres[il] = c
        # Sq per kv head from train Q
        qtr = np.concatenate([np.arange(*qbounds[s]) for s in train_seqs])
        A = np.eye(1024, dtype=np.float32)
        for h in range(2):
            q = Q[qtr][:, h * 8:(h + 1) * 8].astype(np.float32).reshape(-1, 256)
            Sq = (q.T @ q) / len(q)
            Sq *= 256.0 / max(np.trace(Sq), 1e-12)
            A[h * 256:(h + 1) * 256, h * 256:(h + 1) * 256] = Sq + 1e-3 * np.eye(256, dtype=np.float32)
        evals, evecs = np.linalg.eigh(A)
        evals = np.clip(evals, 1e-6, None)
        Wh = (evecs * np.sqrt(evals)) @ evecs.T
        Wih = (evecs / np.sqrt(evals)) @ evecs.T
        W_half[il], W_invhalf[il] = Wh.astype(np.float32), Wih.astype(np.float32)
        Xs[il] = (x - c) @ Wh
    Y = np.concatenate([Xs[il] for il in LAYERS], axis=1)  # [N,10240] whitened
    Ytr = torch.from_numpy(Y[tr]).to(dev)
    Yhe = torch.from_numpy(Y[he]).to(dev)
    print("Y", Y.shape, "load+whiten secs", round(time.time() - t0, 1), flush=True)

    # PCA init via randomized SVD
    r = args.r
    gen = torch.Generator(device=dev).manual_seed(0)
    Omega = torch.randn(Ytr.shape[1], r + 32, generator=gen, device=dev)
    Qb, _ = torch.linalg.qr(Ytr @ Omega)
    for _ in range(2):
        Qb, _ = torch.linalg.qr(Ytr @ (Ytr.T @ Qb))
    B = Qb.T @ Ytr
    Ub, S, Vt = torch.linalg.svd(B, full_matrices=False)
    P = Vt[:r].T.contiguous()  # [10240, r] loadings
    print("pca var frac", float((S[:r] ** 2).sum() / (Ytr ** 2).sum()), flush=True)

    def quantize(u, step):
        return 2 * torch.floor(u / step + 8).clamp(0, 15) - 15

    # alternating: encoder scores -> quantize -> LS decoder per layer -> refit encoder
    E = P.clone()  # whitened-space encoder [10240, r]
    step = None
    D = None
    for it in range(args.iters):
        U = Ytr @ E
        if step is None:
            step = STEP * U.std(0).clamp_min(1e-12)
        Z = quantize(U, step)
        # decoder LS per layer with ridge
        D = torch.empty(r, Y.shape[1], device=dev)
        G = Z.T @ Z + 1e-3 * len(Z) * torch.eye(r, device=dev)
        D = torch.linalg.solve(G, Z.T @ Ytr)
        rel = float(((Ytr - Z @ D) ** 2).sum() / (Ytr ** 2).sum()) ** 0.5
        print(f"iter {it} train whitened rel_err {rel:.4f} at_limit {float((Z.abs() == 15).float().mean()):.4f}", flush=True)
        # encoder refit: least squares Y -> Z (ridge), keep scale via step fixed
        Gy = Ytr.T @ Ytr + 1e-2 * len(Ytr) * torch.eye(Y.shape[1], device=dev) if False else None
        # cheaper: E = D^T (D D^T)^-1 scaled to match score std per var
        DDt = D @ D.T + 1e-3 * torch.eye(r, device=dev)
        E_new = D.T @ torch.linalg.solve(DDt, torch.eye(r, device=dev))
        U_new = Ytr @ E_new
        scale = (U.std(0) / U_new.std(0).clamp_min(1e-12))
        E = E_new * scale
    # final heldout
    def encode(Yx):
        return quantize(Yx @ E, step)
    Zhe = encode(Yhe)
    Yhat_he = Zhe @ D
    metrics = {"r": r, "train_tokens": int(len(tr)), "held_tokens": int(len(he)),
               "held_whitened_rel_err": float(((Yhe - Yhat_he) ** 2).sum() / (Yhe ** 2).sum()) ** 0.5,
               "at_limit": float((Zhe.abs() == 15).float().mean())}
    # per-layer K/V rel err in original space + attention-output proxy
    per_layer = {}
    rng = np.random.default_rng(0)
    for li, il in enumerate(LAYERS):
        sl = slice(li * 1024, (li + 1) * 1024)
        xh_w = Yhat_he[:, sl].cpu().numpy()
        xh = xh_w @ W_invhalf[il] + centres[il]
        K, V, Q = data[il]
        x = np.concatenate([K, V], axis=1).astype(np.float32)[he]
        rel_k = float(np.linalg.norm(x[:, :512] - xh[:, :512]) / np.linalg.norm(x[:, :512]))
        rel_v = float(np.linalg.norm(x[:, 512:] - xh[:, 512:]) / np.linalg.norm(x[:, 512:]))
        # attention proxy: sampled heldout queries, dense causal window 2048 within held seq 4
        a, b = bounds[held_seqs[0]]
        n = b - a
        qoff = qbounds[held_seqs[0]][0]
        pos = rng.choice(np.arange(2048, min(n, 4096)), size=min(128, n - 2048), replace=False)
        errs, coss = [], []
        Kh, Vh = xh[:, :512], xh[:, 512:]
        # held indices offset: he starts at bounds[4][0]
        base = bounds[held_seqs[0]][0] - he[0]
        for p in pos:
            for h in range(2):
                q = Q[qoff + p, h * 8:(h + 1) * 8].astype(np.float32)  # [8,256]
                idx = np.arange(base + p - 2048, base + p + 1)
                ke = x[idx, h * 256:(h + 1) * 256]; kr = Kh[idx, h * 256:(h + 1) * 256]
                ve = x[idx, 512 + h * 256:512 + (h + 1) * 256]; vr = Vh[idx, h * 256:(h + 1) * 256]
                for g in range(8):
                    se = ke @ q[g] / 16.0; sr = kr @ q[g] / 16.0
                    pe = np.exp(se - se.max()); pe /= pe.sum()
                    pr = np.exp(sr - sr.max()); pr /= pr.sum()
                    oe, orr = pe @ ve, pr @ vr
                    errs.append(np.linalg.norm(oe - orr) / max(np.linalg.norm(oe), 1e-9))
                    coss.append(float(oe @ orr / max(np.linalg.norm(oe) * np.linalg.norm(orr), 1e-9)))
        per_layer[str(il)] = {"rel_k": rel_k, "rel_v": rel_v,
                              "attn_out_rel_err_mean": float(np.mean(errs)),
                              "attn_out_cos_mean": float(np.mean(coss))}
        print(il, per_layer[str(il)], flush=True)
    metrics["per_layer"] = per_layer
    metrics["attn_out_rel_err_mean"] = float(np.mean([v["attn_out_rel_err_mean"] for v in per_layer.values()]))
    metrics["attn_out_cos_mean"] = float(np.mean([v["attn_out_cos_mean"] for v in per_layer.values()]))
    # fold to original space: E_l [1024,r], D_l [r,1024]
    E_np, D_np = E.cpu().numpy(), D.cpu().numpy()
    codec = {"r": r, "levels": 16, "step": step.cpu(), "layers": LAYERS,
             "centre": {il: torch.from_numpy(centres[il]) for il in LAYERS},
             "E": {}, "D": {}}
    for li, il in enumerate(LAYERS):
        sl = slice(li * 1024, (li + 1) * 1024)
        codec["E"][il] = torch.from_numpy((W_half[il] @ E_np[sl]).astype(np.float16))
        codec["D"][il] = torch.from_numpy((D_np[:, sl] @ W_invhalf[il]).astype(np.float16))
    torch.save(codec, args.out)
    metrics["codec_bytes"] = pathlib.Path(args.out).stat().st_size
    metrics["code_bytes_per_token"] = r // 2
    metrics["secs"] = round(time.time() - t0, 1)
    pathlib.Path(args.out + ".json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))

if __name__ == "__main__":
    main()
