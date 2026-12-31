# KVBits-Pascal

**KV-cache compression kernels and a Qwen4 codec for NVIDIA Pascal (`sm_60`), measured on Tesla P100 hardware.**

**Kernels de compresión de KV cache y un codec para Qwen4 en NVIDIA Pascal (`sm_60`), medidos en hardware Tesla P100.**

> Status: research release. The full quality gate defined for this project
> (≥0.98 needle retention) **does not pass yet**. Numbers below are measured,
> with caveats. / Estado: publicación de investigación. La puerta completa de
> calidad definida para el proyecto (retención de aguja ≥0.98) **todavía no
> pasa**. Los números son medidos, con sus caveats.

## What this is / Qué es

[KVBits](https://github.com/hashgrid-labs/kvbits) (Lucian Bicsi / Hashgrid)
compresses the KV cache of every layer into a shared int4 code and attends
without unpacking it. Its fast paths require Ampere-or-newer GPUs. This
repository ports that idea to Pascal:

- an `sm_60` CUDA decode kernel using native HFMA2 half2 arithmetic
  (no tensor cores, no `mma`, no `cp.async` — Pascal has none of those);
- a Python wrapper (`python/kvbits_sm60.py`) with an 8-launch-per-layer fast path;
- a codec for Qwen4-35B-A3B built by reconstruction from dumped Q/K/V
  activations (no end-to-end "heal" training — see limitations);
- a generalized Qwen4-geometry kernel (Hq16/Hkv2/head_dim 256, partial RoPE-64).

KVBits comprime el KV cache de todas las capas en un código int4 compartido y
atiende sin desempaquetarlo. Sus rutas rápidas exigen Ampere o más nuevo. Este
repositorio lleva esa idea a Pascal: kernel CUDA `sm_60` con HFMA2 half2 nativo,
wrapper Python de 8 lanzamientos por capa, un codec para Qwen4-35B-A3B construido
por reconstrucción desde activaciones Q/K/V volcadas (sin entrenamiento "heal"
de extremo a extremo) y un kernel generalizado a la geometría Qwen4.

## Measured results / Resultados medidos

Hardware: 2× Tesla P100 16 GB (GP100, `sm_60`), 150 W/card cap, CUDA 12.9
toolkit, PyTorch 2.5.1+cu121, fp16. Kernel microbenchmarks: one P100,
median of 5×20, synthetic codes (declared).

### Kernel, Qwen3-4B geometry (36 layers)

| Context S | This kernel (ms/layer) | Exact SDPA (ms/layer) | Speedup |
|---:|---:|---:|---:|
| 1,024 | 0.159 | 0.338 | 2.12× |
| 4,096 | 0.283 | 1.208 | 4.26× |
| 32,768 | 1.431 | 9.406 | 6.57× |
| 65,536 | 2.712 | 18.804 | 6.93× |

Correctness: synthetic suite 27/27 (cosine 1.000000, rel. L2 ≤7e-4);
full-model ES/EN vs. the PyTorch reference top-1 ES 0.969 / EN 1.000,
KL 1e-5. Code memory 2,048 B/token vs. 147,456 B/token exact KV.

### Codec, Qwen4-35B-A3B (10 full-attention layers, exact KV 20,480 B/token)

Publishable variant **r=4096 + 32 exact sink tokens**: 2,048 B/token codes
+ 3.28 MB fixed exact sinks/window ≈ **2,098–2,150 B/token amortized at
64k/32k (≈9.5–10×)**.

Needle gate (n=40/cell, paired prompts, retention vs. exact):

| Variant | Total | ES | EN | Bench-mini (30 code tasks) |
|---|---:|---:|---:|---:|
| r=2048 (20×) | 0.954 | 0.941 | 0.966 | 21/30 (0.778) |
| **r=4096+sinks32 (~10×)** | **0.967** | **1.006** | **0.929** | **27/30 (1.000)** |

Gate bar: ≥0.98 total, no family <0.95, bench ≥0.98, teacher-forced
top-1 ≥0.95 at 4k/16k. **Not met**: EN 64k reasoning loops
(EN 0.929, one family 0.817) and 16k top-1 0.750 remain. Spanish needle
and bench-mini pass at 10×. The missing piece is end-to-end heal training,
which upstream does on resident bf16 models; Qwen4's bf16 weights
(113.68 GB) do not fit the test machine, so this codec was built by
reconstruction only.

Variante publicable **r=4096 + 32 tokens sink exactos**: ~2,098–2,150 B/token
amortizados (≈9.5–10×). Retención de aguja total 0.967 contra vara 0.98:
español 1.006 y bench-mini 27/30 pasan; inglés a 64k (0.929, bucles de
razonamiento) y top-1 a 16k (0.750) no. Falta el entrenamiento "heal".

### Qwen4-geometry kernel

Synthetic correctness 12/12 (cosine ≥0.9999999). Microbenchmark r=2048:
0.472 ms/layer at n=2048, 2.866 at 32k, 5.855 at 64k — 4.6× vs. exact
PyTorch SDPA at 32k/64k. Declared caveat: that baseline is not the sparse
attention of production P100 engines; against that, this kernel is not yet
competitive in decode, and it is not integrated into a production engine here.

## What this does not do yet / Qué no hace todavía

- It does not pass the ≥0.98 full quality gate (see above).
- It is not a drop-in engine: integration was tested in a fork behind a
  default-off flag; production engines are untouched.
- No heal-trained codec; reconstruction-only quality ceiling is documented
  in `docs/PHASE3E.md` and `docs/PHASE4B.md`.
- Pascal only, fp16 only. CUDA 13 dropped `sm_60`; use CUDA ≤12.9.

## Reproduce / Reproducir

Requirements: Tesla P100 (or other GP100 `sm_60`), CUDA 12.9 toolkit,
PyTorch 2.5.1+cu121 (pin it — newer torch drops Pascal), upstream KVBits
checkout in `$KVBITS_SRC`.

```bash
# build the Qwen3-4B-geometry kernel
nvcc -O3 -arch=sm_60 -maxrregcount=192 -shared -Xcompiler -fPIC \
  kernels/online_sm60_v3.cu -o libkvbits_sm60.so

# correctness + microbenchmark (needs Qwen3-4B weights + upstream codec)
PYTHONPATH=$KVBITS_SRC python scripts/phase2c_correctness.py
PYTHONPATH=$KVBITS_SRC python scripts/phase2c_microbench.py
```

Codec asset: `codec/MANIFEST.md` lists the r=4096 codec file, size and
SHA-256. It is distributed as a release asset, not in git history.
Phase reports with full methodology live in `docs/`; raw result JSON in
`results/`.

## Attribution and license / Atribución y licencia

KVBits is © 2026 Lucian Bicsi, Hashgrid, under the MIT + NO CLAUDE License
(MITNC-1.0); see `LICENSE`. That license's exclusion and flow-down terms
apply to derivative works, including this one. No Anthropic/Claude system
participated in this port. Engine lineage acknowledged: Junk GPU Lab
(404 Engine), Megla123 (Scream-P100), Niko1221 (Strata).

KVBits es © 2026 Lucian Bicsi, Hashgrid, bajo licencia MIT + NO CLAUDE
(MITNC-1.0); ver `LICENSE`. Sus términos de exclusión y propagación aplican
a obras derivadas, incluida esta. Ningún sistema Anthropic/Claude participó
en este port.

— Christeck Labs
