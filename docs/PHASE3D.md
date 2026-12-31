# Fase 3 ruta D — hook, volcado y primer codec (2026-12-30, madrugada)

Autorización 03:33–03:35 CST: ruta D, hook autorizado, empezar por r=1024 y probar;
r=2048 solo respaldo si r=1024 no pasa retención.

## Hook en fork separado (404 producción intacto)

- Fork: `$Q4E_FORK/` (git propio; commits ce041fd hook,
  layout, sassfix_hazards). Binario fork 47 MB, build sm_60 con sassfix (6448→1612
  conflictos). El binario/perfil del 404 original no se tocaron.
- Punto exacto: prefill chunked-read, `Chunk::attn_pre` en `src/q4e_pf_read.cuh` tras
  `k_w_attn_prep<<<dim3(9,T),256>>>`. Capas QSA il=3,7,…,39 (`L.attn=(il+1)%4==0`).
  Por tarjeta: 8 cabezas Q de 16 y 1 cabeza KV de 2. `qkv[t][4608]`: cabeza h en
  h*512 (256 Q post-norm post-RoPE-parcial-64 + 256 gate), K en 4096, V en 4352.
  `Kc/Vc[pos][256]` fp16 por capa/tarjeta; con dos tiers `kt.Kh/Vh` ya viven en host.
- Hook `kvbits_dump()`: env `Q4E_KVBITS_DUMP=/path/prefix` (apagado por defecto),
  `Q4E_KVBITS_DUMP_QMAX` capa filas Q/secuencia. Solo lectura: sync del stream,
  copia Q/K/V a disco, nunca escribe memoria de dispositivo. Decode no se toca.
  Formato: `{prefix}_L{il}_c{card}_{q,k,v}.f16` + `{prefix}_c{card}.meta.jsonl`
  (seq, il, card, pos0, rows, q_rows). Q [rows][8][256], K/V [rows][256], fp16.
- Verificación salidas: mismo prompt temp 0, 256 tokens, fork hook OFF vs ON:
  contenido y reasoning **idénticos** (solo difirió `cached_tokens` por reinicio).
  Logprobs no expuestos por la API en esta ruta (null); diff de texto es la prueba.
- Parche reproducible: `phase3d_apply_hook.py` en kvbits-pascal.

## Corpus y volcado (medido)

Público, dominio público, sin datos privados, descarga chica (3.2 MB total):
Project Gutenberg Don Quijote ES (2,168,392 B, sha256 1d0eb85c…), Pride and
Prejudice EN (738,046 B, 81300b79…), Frankenstein EN (421,633 B, 06c37d2c…).
6 secuencias por API (prefill, max_tokens=1): ES×2 + EN×2 calibración (~64k
caracteres c/u), ES+EN held-out (~16k c/u). Driver `phase3d_dump_driver.py`.
Filas volcadas: seq 18581/15302/18595/14739 calibración, 4705/3815 held-out
(prompt_tokens−1: el último token va por decode). Total 75,737 posiciones,
Q capado a 8,192/secuencia. **Dump en disco: 4.6 GB** (`dump/calib*`, 62 archivos).
Prefill con dump ~10 s/secuencia de ~15–18k tokens.

## Codec por reconstrucción (pipeline parametrizado en r)

`phase3d_build_codec.py`: x_l=[K(512),V(512)] por capa, centrado, blanqueo con
métrica Sq de queries para K (V identidad: W_O sin des-cuantizar aún, declarado),
PCA aleatorizada sobre concatenado blanqueado [N,10240], código compartido int4
niveles 16 (grid 0.335·std, upstream), decoder LS + refit encoder alternante,
plegado a E_l/D_l fp16 por capa. `phase3d_greedy_codec.py`: + búsqueda greedy al
escribir (upstream search) y eval de escala LS por token. Refinamiento por
gradiente STE (`phase3d_refine_codec.py`) **divergió** a lr 2e-3 y 2e-4
(held_rel 0.27→0.53): descartado y documentado, no usado.

Resultados held-out (8,520 tokens ES+EN; proxy atención densa ventana 2048,
128 queries × 2 cabezas × 8 grupos por capa, Q real):

| codec | B/tok | rel. blanqueado | attn-out rel err | attn-out cos | tamaño |
|---|---|---|---|---|---|
| r=1024 PCA+LS | 512 (40×) | 0.279 | 0.269 | 0.953 | 42.0 MB |
| r=1024 +greedy | 512 | 0.277 (+escala 0.274) | 0.272 | 0.952 | 42.0 MB |
| r=2048 PCA+LS | 1,024 (20×) | ~0.21 | 0.206 | 0.974 | 83.9 MB |
| r=2048 +greedy | 1,024 | 0.211 con escala | 0.209 | 0.973 | 83.9 MB |

Por capa r=1024: rel_k 0.27–0.42, rel_v 0.33–0.61 (peor capa 35 V=0.61,
attn cos 0.858). PCA captura 93.7% varianza a r=1024, 97.0% a r=2048.

## Veredicto honesto

**r=1024 no pasa retención preliminar** con margen claro en el proxy (cos 0.953,
error de salida de atención 27%): por eso se probó r=2048, que mejora
(cos 0.974, err 21%) pero tampoco demuestra la puerta ≥98%. Esto **no** es la
puerta: aguja/RULER, bench-mini y KL/logits exigen integrar el codec en el
motor (fase 4, kernel generalizado Hq16/Hkv2/d256/RoPE-64). Lo probado hoy:
hook sin alteración, volcado real ES+EN, pipeline completo y números de
reconstrucción. Lo pendiente de la puerta: todo lo que requiere decode con codec.

Palancas antes de rendirse con r=1024 (orden sugerido): métrica V con W_O real
(des-cuantizar GGUF), offset mu RoPE de claves (upstream), asignación de vars
por capa (capa 35 pide más), escala LS por token (+40 B/tok, medido −0.004 rel),
más calibración (el dump cuesta ~1 min), y refinamiento STE bien escalado.
Si tras eso r=1024 sigue débil, r=2048 (20×) es el respaldo ya construido.

## Estado

404 original restaurado y verificado al cierre (ver reporte). Commits en
kvbits-pascal y en el fork. Dump y corpus fuera de git (tamaño), rutas arriba.
