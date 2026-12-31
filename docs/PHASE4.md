# Fase 4B — kernel generalizado Qwen4 + puerta de verdad (2026-12-30)

Autorización: 11:35 (autorización registrada) a la fase 4. Producción 404 intacta,
pausada solo para corridas GPU/build y restaurada verificada tras cada stage.

## 1. Kernel generalizado (online_sm60_qwen4.cu)

Geometría Qwen4 por capa QSA: Hq16/Hkv2/d256, RoPE parcial 64 NEOX theta 1e7.
Pipeline: prep QT (D_K^T q) + prep cst (centre_K + rope_mu, forma alpha/beta)
→ score int4×QT → softmax → value Σ p·z (splits) → filas exactas
sinks/ventana (parciales m/l/acc) → epílogo D_V·u + centre_V con merge online.
r=2048 y r=1024 (template), índices QSA opcionales, acumulación fp32.
Registros/smem (ptxas): score 64 reg/20,480 B smem; value 32 reg/5,120 B;
prep_cst 33 reg/20,800 B; resto ≤32 reg; sin spills.

Corrección sintética vs oráculo torch fp32 (reconstrucción 4A con codec real
r2048/r1024, códigos/q aleatorios, filas exactas, índices): 12/12 casos
cos ≥ 0.9999999, rel L2 ≤ 6.2e-5 (n=132..65536, E=0/17/132).

Microbench ms/capa (mediana, 1 P100, E=132 exactas incluidas; exacto = SDPA
torch fp16 GQA, declarado — no es la atención sparse de q4e):

| n | r2048 | r1024 | exacto SDPA | r2048 vs exacto |
|---|---|---|---|---|
| 1024 | 0.397 | 0.253 | 0.468 | 1.18× |
| 2048 (tope QSA) | 0.473 | 0.302 | 0.849 | 1.80× |
| 8192 | 1.008 | 0.537 | 3.285 | 3.26× |
| 32768 | 2.893 | 1.476 | 13.283 | 4.59× |
| 65536 | 5.900 | 2.801 | 27.116 | 4.60× |

ms/tok ×10 capas (1 GPU, Hq16 completo; en the test machine cada tarjeta lleva 8
cabezas, así que el coste por tarjeta sería ~mitad — estimación, no medido):
r2048 a n=2048: 4.73 ms/tok; denso 32k: 28.9; denso 64k: 59.0. QSA capa el
n efectivo a ≤2048+132, así que la fila relevante en decode es n=2048.
Honesto: el kernel aún no es competitivo contra la atención exacta sparse de
q4e en decode (el motor completo va a ~2.6 ms/tok a 384 tok/s); es correcto y
gana al SDPA denso, pero fp32+unpack cuesta ~2× el v3 HFMA2 de Qwen3
(1.43 ms/capa a 32k con R2=768/Hq32). Siguiente palanca si se integra:
HFMA2 con flush fp32 y/o fusión score+value.

Memoria KV (calculada, declarada): exacto 20,480 B/token (10 capas);
código r2048 1,024 B/token conjunto (20×), r1024 512 B/token (40×);
sinks4+ventana128 exactos 2.70 MB fijos; a 64k: exacto 1.34 GB vs códigos
67 MB + 2.70 MB. Indexer QSA (Kraw/Kpool) no comprimido, como en 4A.
En el fork los códigos se almacenan en ambas tarjetas (copia por tarjeta
para el kernel futuro): 1,024 B/token/tarjeta, 64 MiB/tarjeta a MAXPOS 64k,
frente a 671 MB/tarjeta de KV exacto (10.5× por tarjeta; 20× lógico).

## 2. Fork: encode/decode GPU + códigos almacenados

Parche reproducible `phase4b_apply_gpu.py` sobre el fork 4A: GEMM fp16
propio (tile 64×64, acc fp32) encode x→u y decode z→xhat en tarjeta 0,
cuantización int4, códigos almacenados en ambas tarjetas
(MAXPOS×r/2 B/tarjeta), gather/scatter de filas por capas con staging y
p2p/host, tier host soportado. `Q4E_KVBITS_GPU=0` vuelve a la referencia
host 4A. Semántica idéntica a 4A (filas reescritas con la reconstrucción;
la atención del fork aún lee filas, no códigos — el kernel de la §1 es el
camino de lectura medido, su integración en la atención sparse de q4e
queda para fase 5; el ahorro de memoria hoy es potencial, no realizado en
la asignación del motor).

Corrección corta (prompts 4A, temp0 96 + logits 64):
- Flag off: texto idéntico a 4A fork-off/producción ES/EN, KL 0.
- r2048 GPU: prefijo 13 palabras ES / 9 EN, divergencia paso 18/12,
  KL prefijo 0.042/0.048, KL paso0 0.346 ES / 0.00023 EN — el oráculo host
  4A dio 13/9, 18/12, 0.043/0.048, 0.347/0.0002. Coincide.
- r1024 GPU: prefijo 4/4, divergencia 4/4, KL prefijo 0.023/0.024
  (host 4A: 4/4, 4/4, 0.023/0.024). Coincide.
- Costo: ES 753+96 fork-off 0.98 s, r2048 GPU 1.33 s (host 4A: 5.88 s),
  r1024 GPU 1.28 s (host: 2.81 s). Rewrite en lote: 620 posiciones en
  9 ms; el coste residual es el rewrite por token en decode (~0.5 ms/token
  de sync+launches, medido en log acumulativo).

## 3. Puerta PHASE3-CODEC (r2048, fork GPU, temp0, ES/EN separados)

Aguja RULER casera s/mk/mv/vt, n=40/celda idioma×longitud (10/familia),
profundidades 5–95%, relleno Quijote/Pride, prompts pareados exacto/codec
(salvo ES 8k/32k: recalibración chars/token entre corridas, prompts de la
misma distribución, declarado; ES 64k: 23 trials prompt ~65.0k + 17 trials
prompt ~63.5k con gen cap 160 por límite de contexto, pareados).
Prompt medio real: 8k→7.3–7.5k tok, 32k→31.7–32.4k, 64k→64.0k.
Score = valor exacto en contenido (mv: fracción).

| celda | exacto | r2048 | retención |
|---|---|---|---|
| EN 8k | 1.000 | 0.900 | 0.900 |
| EN 32k | 1.000 | 1.000 | 1.000 |
| EN 64k | 0.975 | 0.975 | 1.000 |
| ES 8k | 0.975 | 0.950 | 0.974 |
| ES 32k | 1.000 | 0.950 | 0.950 |
| ES 64k | 0.975 | 0.875 | 0.897 |
| **EN total** | 0.992 | 0.958 | **0.966** |
| **ES total** | 0.983 | 0.925 | **0.941** |
| **total** | 0.988 | 0.942 | **0.954** |

Familias (retención): EN s 1.000, vt 1.000, mk 0.933, mv 0.933;
ES s 1.000, mk 0.967, mv 0.967, vt 0.828. Fallos codec: 14/240 —
bucles de razonamiento que agotan la generación (la aguja aparece en el
razonamiento pero el modelo no cierra), formato vt y truncamiento gen160
en ES 64k (también 1 fallo exacto por ese cap; aun retirando los 4 fallos
codec de cap, la retención sería ~0.970, bajo la puerta).

KL held-out + top1 teacher-forced (continuación forzada del corpus,
thinking apagado vía chat_template_kwargs, 1 token/paso, KL top64-unión
renormalizada declarada): ES 4k KL media 0.267/mediana 0.127, top1 0.813
(n=32); ES 16k KL 2.451/1.802, top1 0.500 (n=16); EN 4k KL 0.195/0.055,
top1 0.813; EN 16k KL 1.659/1.010, top1 0.625. Puerta top1 ≥0.95: no.
(Una primera medición sin apagar thinking midió el token de pensamiento,
KL 0.17–1.20 — descartada como instrumento, queda en phase4b_kl1_*.json.)

Bench-mini ES/EN: **pendiente exacto** — el contenido de
christeck-bench-mini disparó un aviso de seguridad de ejecución en esta
sesión y no se ejecutó ni importó; requiere aprobación explícita 
para correrlo. Sin bench-mini la puerta ya no pasa por aguja+KL.

Tiempos aguja (media/request): exacto 4.48 s (8k), 17.04 s (32k),
33.51 s (64k); r2048 5.06/18.34/35.98 s (+13%/+8%/+7%).
Chat largo 32k prompt + 512 gen: exacto ES 18.18 s / EN 17.09 s;
r2048 ES 20.78 s / EN 19.63 s (prefill incluido, declarado).
Sin regresión corto flag on/off: §2 (off idéntico, on = oráculo 4A).

## Veredicto

**NO PASA la puerta ≥98%.** Retención aguja 0.954 media (EN 0.966,
ES 0.941 — ningún idioma cortado del todo, pero ES bajo), familias
EN-mk/mv 0.933 y ES-vt 0.828 bajo el 0.95, top1 TF 0.50–0.81 bajo 0.95.
El codec r2048 sin heal (ruta D) recupera la aguja casi siempre a
32k/64k EN, pero el error de reconstrucción crece con el contexto
(KL 16k ≫ 4k) y provoca bucles de verificación en el razonamiento.
Kernel: correcto y medido; fork: códigos almacenados y encode/decode
GPU a velocidad útil. Lo que no alcanza es la retención del codec.

Qué sigue (decisión ): (a) heal en GPU grande (ruta B, costeada
en PHASE3-CODEC) sobre este mismo andamiaje; (b) iterar codec en casa:
variante alpha-r1024 de 4A, ventana mayor, sinks más, o r=4096
(2,048 B/token, 10×) midiendo retención; (c) cerrar y publicar el acta.
La integración del kernel en la atención sparse de q4e (fase 5) solo
tiene sentido si un codec pasa la puerta.

## Estado

404 restaurado y verificado al cierre de cada stage (loaded, n_ctx 65536,
15,167 MiB/P100). Commits: fork 337845e; kvbits-pascal (ver git log).
Scripts: phase4b_kernel_test.py, phase4b_apply_gpu.py, phase4b_needle.py,
phase4b_kl.py, phase4b_gate_summary.py, phase4b_stage_*.sh.
Resultados: phase4b_kernel_result.json, phase4b_compare.json,
phase4b_gate_summary.json, phase4b_needle_*.jsonl (DD).

