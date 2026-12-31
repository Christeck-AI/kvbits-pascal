# KVBits-Pascal — Fase 1 réplica: acta de preparación (2026-12-30)

Estado: **preparado, NO corrido en GPU.** El 404 Engine sigue residente
(15,167 MiB en cada P100, medido 01:11 CST) y apagarlo requiere palabra
explícita . Además, la primera lectura SSH de esta sesión disparó un
aviso de riesgo de ejecución sobre el contenido de the test machine: hasta que
confirme tras ese aviso, we no importó ni ejecutó código del repo, no cargó
el codec (torch.load weights_only=False), no copió archivos a the test machine y no hizo
git ahí. Todo lo de abajo es lectura de texto plano + aritmética.

## Lo leído (kvbits-src en the test machine, texto plano)

- API pública (`kvbits/__init__.py`, `cache.py`, README Quick Start):
  `kvbits.register_attention()`, `kvbits.Codec.load(path, device)` /
  `Codec.from_pretrained(...)`, modelo HF con `attn_implementation="kvbits"`,
  `kvbits.KVBitsCache(codec, max_len=...)` como `past_key_values` en generate.
- Codec folded (`Codec.load`, cache.py:170): dict con `layers` (Layer con
  WK/WV fp16, sK/sV, cK_f/cV_f, mu, g2/s2), `E_f` fp16 por capa, `sE`,
  `e_bias`, y geometría `r, r_layer, g, levels, theta, H_kv, H_q, d,
  sinks, window, block, slices, inv_freq, cyclic`.
- Encode: `Codec.encode_layer_into` + `quantize_pack` — torch puro
  (mm fp16→fp32 en CUDA). Sin Triton.
- Decode rápido: NO usable en Pascal tal cual.
  - Kernel CUDA fusionado: `_load_online_cuda` devuelve None si major<8
    (decode_kernel.py:44). Nuestro `online_sm60.cu` aún no está cableado
    a `Decoder` (eso es fase 2).
  - Decoder de dos pasadas: kernels Triton (sin soporte sm_60).
  - **Ruta de réplica fase 1: referencia PyTorch.** `KVBitsCache.attend()`
    cae a `_attend_cpu()` (torch puro sobre WK/WV folded, en el device de
    los tensores) cuando `cache.dec is None`. En CUDA el constructor crea
    Decoder, así que el script pone `cache.dec = None` tras construir.
    Mide corrección del codec en Pascal, no velocidad.
- Ventana exacta: sinks=4 + window=128. Hasta la posición 132 la atención
  es exacta; un prompt corto no ejercita el codec. La réplica usa prompts
  ES/EN de varios cientos de tokens y compara logits paso a paso en decode.
- Tests upstream: `tests/test_cache.py` (CPU, modelo dummy; incluye
  generate con KVBitsCache y equivalencia del encoder folded),
  `test_decode_kernel.py` (Triton), `test_online.py` (CUDA fusionado).
  Scripts: bench_batch/capacity/decode/online/splits, eval_longbench/suite,
  genrun. Ninguno es la réplica chica ES/EN; por eso script propio.
- CLI: `kvbits generate --model ... --codec ...` existe, pero usa la ruta
  rápida (online/Triton) y no compara contra baseline: no sirve en P100.

## Geometría Qwen3-4B (config.json leído en the test machine)

36 capas, H_q=32, H_kv=8, head_dim=128, hidden=2560, vocab=151936,
rope_theta=1e6, tie_word_embeddings, dtype bf16 en disco (7.6 GB, 3 shards).

- KV exacto fp16/bf16: 36×8×128×2(K,V)×2 B = **147,456 B/token** (144 KiB).
- Código KVBits: r=4096 int4 = **2,048 B/token** (72× solo códigos).
- Exacto fijo sinks+ventana: 36×8×132×128×4 B ≈ 19.5 MB.
- Codec esperado (nombre sector1536_r4096 + comando train del README):
  r=4096, r_layer=1536, g=256, levels=16. Tamaño cierra: WK+WV por capa
  2×(8×128×1536×2 B)=6 MiB y E_f 2048×1536×2 B=6 MiB; 36 capas ×12 MiB
  = 432 MiB ≈ 453.8 MB del archivo (453,828,691 B según contexto verificado).
  Pendiente confirmar formas reales cargando el codec en CPU
  (`--dry-run --check-codec-cpu`), tras el sí  al aviso de riesgo.

## dtype: fp16, no bf16 (desviación deliberada, a confirmar)

GP100 no tiene ruta bf16; torch bf16 en sm_60 cae a fallback o error por op.
fp16 es nativo en P100 y el codec ya es fp16. Ambos brazos (baseline exacto
y KVBits) corren en el mismo dtype, comparación justa. El script acepta
`--dtype bf16` si quiere intentarlo igual.

## Estimación VRAM (una P100 16 GiB)

- Modelo 4.02B params × 2 B ≈ 8.0 GB (7.5 GiB)
- Codec en GPU ≈ 0.45 GB
- Cache KVBits max_len=4096: códigos 8 MB + ventana exacta ~19.5 MB
- Activaciones prefill ~600-900 tok + logits vocab 152k: <1 GiB esperado
- **Total esperado ~9-10 GiB; el script exige ≥11 GiB libres** y sale con
  mensaje claro si no (no mata procesos ajenos). Con el 404 residente
  (~1.2 GiB libres) se niega a arrancar, como debe.

## Script preparado

`replica_phase1.py` (en este workspace; falta copiarlo a
`./` en the test machine y commitear ahí):
- `--dry-run`: chequea config/geometría y archivos sin cargar modelo ni GPU;
  `--check-codec-cpu` añade carga del codec en CPU y chequeo de formas.
- Corrida completa: baseline exacto (DynamicCache, SDPA vía el forward
  kvbits) vs KVBits referencia, prompts ES/EN largos, decode greedy
  32 tok temp 0, comparación teacher-forced de logits (top-1, argmax en
  top-5 baseline, max|Δlogit|, KL), texto libre de ambos brazos, memoria
  KV y pico VRAM; JSON de salida.
- Verificado hasta ahora: solo sintaxis de este script (py_compile local).
  Imports en el venv de the test machine, carga de codec y dry-run en the test machine: pendientes
  del sí  tras el aviso de riesgo. Ningún resultado de réplica aún.

## Comando exacto cuando libere una P100

```bash
# en the test machine, tras apagar/pausar el 404 en una tarjeta (palabra )
cd .
PYTHONPATH=$KVBITS_SRC venv/bin/python replica_phase1.py --dry-run --check-codec-cpu
PYTHONPATH=$KVBITS_SRC venv/bin/python replica_phase1.py \
  --model models/Qwen3-4B \
  --codec codec/kvbits_qwen3-4b_sector1536_r4096_folded.pt \
  --device cuda:0 --out replica_phase1_result.json
```

Puerta fase 1: top-1 agreement alto y texto libre coherente ES/EN con la
referencia PyTorch ⇒ la idea sobrevive en Pascal; sigue cablear
`online_sm60.cu` a Decoder (fase 2) para velocidad.

## Resultados — corrida en the test machine, 2026-12-30 01:15–01:17 CST [medido]

autorizó ejecutar pese al aviso de riesgo y apagar el 404. 404
(server.py pid 4324 + q4e pid 4364) apagado con SIGTERM limpio; ambas P100
liberaron VRAM (5 MiB). Dry-run `--check-codec-cpu`: PASS (geometría y
formas del codec en CPU).

Dos fallos de compatibilidad en el camino, corregidos en NUESTRO script sin
tocar kvbits-src (logs `replica_phase1_attempt1_outdtype.log`,
`replica_phase1_attempt2_json.log`):
1. Upstream `cache.py:242` usa `torch.mm(..., out_dtype=float32)`, kwarg que
   torch 2.5.1+cu121 no tiene. Shim en replica_phase1.py: emula out_dtype
   convirtiendo entradas fp16->fp32 (exacto) y acumulando en fp32.
2. Escritura del JSON con locale ASCII en the test machine: `encoding="utf-8"` explícito.

Corrida final: exit 0, 26.4 s pared, Tesla P100-SXM2-16GB cuda:0, fp16,
pico VRAM asignada 8.34 GiB (modelo 7.97 GiB). Log: `replica_phase1.log`,
datos: `replica_phase1_result.json`.

| prompt | tokens | top-1 | argmax en top-5 base | max\|Δlogit\| media/máx | KL media |
|---|---|---|---|---|---|
| ES | 586 | 0.875 (28/32) | 0.969 | 1.889 / 5.457 | 0.0330 |
| EN | 407 | 0.969 (31/32) | 1.000 | 2.846 / 5.438 | 0.0939 |

Texto libre (greedy, 32 tok):
- ES baseline: "**Ventaja principal de comprimir la caché KV:** [Aquí se
  escribirá la respuesta] P.D. El texto debe ser de"
- ES KVBits: "**Ventaja principal de comprimir la caché KV:** Reducir el uso
  de memoria y mejorar el rendimiento al procesar secuencias más"
- EN baseline: "The main advantage of compressing the KV cache is that it
  reduces memory usage and allows for longer context lengths by reusing
  information across different tokens. Okay, so"
- EN KVBits: "The main advantage of compressing the KV cache is that it
  reduces memory usage, allowing for longer context lengths without
  increasing the model's memory footprint. Okay, so"

Memoria KV: código 2,048 B/token vs exacto 147,456 B/token (72× en códigos);
ventana exacta fija 19,464,192 B. A estas longitudes cortas el total KVBits
(códigos preasignados 8,388,608 B para max_len + ventana) aún no luce el 72×;
la ventaja crece con la secuencia.

### Veredicto puerta fase 1: PASA (corrección), con caveats
La idea sobrevive en Pascal: el codec preentrenado corre en la P100 vía
referencia PyTorch, con acuerdo top-1 87.5% ES / 96.9% EN, argmax casi
siempre en el top-5 del baseline, KL baja y texto libre coherente en ambos
idiomas. Caveats honestos: prompts cortos (407–586 tok), 32 pasos, fp16 en
ambos brazos, sin LongBench/RULER, y velocidad NO medida (referencia
PyTorch, no el kernel). Siguiente puerta: fase 2, cablear online_sm60.cu a
Decoder y microbench de velocidad; el shim out_dtype queda documentado como
parche de compatibilidad torch 2.5.1 para la comunidad P100.
