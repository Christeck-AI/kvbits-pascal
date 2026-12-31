# Fase 3e — palancas de rescate r=1024 (2026-12-30)

Autorización 10:35 CST ((autorización registrada)): ablación por palanca contra
baseline fase 3D, combinar solo ganadoras, veredicto r=1024 vs r=2048.

**Umbral de rescate declarado antes de correr:** combinado r=1024 con
cos ≥0.970 y error ≤0.22 en held-out ES+EN, ningún idioma bajo cos 0.965.
Fundamento: quedar a ~0.004 de cos del r=2048 medido (0.974/0.206 en 3D)
con mitad de bytes justificaría llevarlo a fase 4; más lejos, no.

Eval: mismo proxy fase 3D (ventana densa 2048, 128 queries/capa, Q real),
extendido a held EN además de ES. Baseline reproducido exacto en ES
(cos 0.9526, err 0.2688 = fase 3D), validación del harness.

## Ablación (una variable a la vez, r=1024, held ES+EN)

| variante | cos ES+EN | err | cos ES | cos EN | Δcos vs base |
|---|---|---|---|---|---|
| baseline | 0.9511 | 0.2732 | 0.9526 | 0.9495 | — |
| 1. métrica V W_O real | 0.9508 | 0.2744 | 0.9524 | 0.9492 | −0.0003 ✗ |
| 2. offset mu RoPE | 0.9518 | 0.2711 | 0.9535 | 0.9502 | +0.0007 ✓ |
| 3. pesos por capa | 0.9551 | 0.2727 | 0.9564 | 0.9539 | +0.0040 ✓ |
| 4. más calibración | 0.9542 | 0.2623 | 0.9546 | 0.9537 | +0.0031 ✓ |
| combinado mu+pesos | 0.9561 | 0.2700 | 0.9572 | 0.9549 | +0.0050 |
| **combinado todo** | **0.9589** | **0.2598** | 0.9592 | 0.9586 | **+0.0078** |
| r=2048 (referencia) | 0.9734 | 0.2084 | 0.9742 | 0.9726 | +0.0223 |

## Palancas, formulación

1. **W_O real:** `blk.{il}.attn_output.weight` extraído de los shards GGUF
   UD-Q4_K_XL (solo lectura, parser propio `phase3e_extract_wo.py`;
   Q8_0 en las 10 capas QSA, dims ne [4096,2048], normas Frobenius
   76.5–101.5 sanas). Métrica V por cabeza KV: A_v = Σ_{g=1..8} Wo_gᵀWo_g
   (bloques de 256 cols por cabeza Q), normalizada traza=256 como Sq.
   Resultado: no gana (−0.0003). La identidad no era el problema.
2. **Offset mu RoPE:** mu_h = media_t(R_posᵀ k_t) sobre las primeras 64
   dims (NEOX, pares i/i+32, theta=1e7 = ROPE_BASE de q4e), restado
   R_pos·mu antes de codificar y sumado al reconstruir (upstream
   `remove_rope_mean`). Normas mu 2.9–4.4 por capa/cabeza. Gana poco.
3. **Reasignación entre capas:** el código es compartido, así que la
   asignación se hace pesando el objetivo por capa: alpha_l =
   clip((err_l/err_media)², 0.5, 3) normalizado media geométrica 1
   (alpha_35=3.33, alpha_31=1.77, alpha_23=0.57), bloque escalado
   √alpha, r total fijo 1024. La palanca individual más fuerte en cos.
4. **Más calibración:** volcado extra con el hook del fork (404 pausado,
   fork cargó en 85 s): ES Quijote offsets 700k/1.1M + EN Pride 450k +
   Frankenstein 250k, 48k caracteres c/u, disjuntos de train/held 3D.
   50,415 posiciones nuevas en 35 s de prefill; train 67,217 → 117,632.
   Dump total en disco 8.1 GB. Gana sobre todo en error (−0.011).

Combinado = solo ganadoras (mu + pesos + extra; W_O fuera). Capa 35,
la peor en 3D (cos ES 0.858), sube a 0.953 ES / 0.949 EN; la peor ahora
es la 31 (0.937/0.931). Codec combinado guardado:
`codec_qwen4_r1024_3e.pt` (41 MB, 512 B/token, 40×).

## Veredicto honesto

**r=1024 no rescatado según el umbral declarado:** combinado 0.9589/0.2598
contra umbral 0.970/0.22 y contra r=2048 0.9734/0.2084. Las palancas
recuperaron ~1/3 de la brecha en cos, no la cerraron. Ninguna palanca
individual fue la bala de plata; el límite parece capacidad del código
(r) en reconstrucción sin heal, no la métrica.

**Recomendación: a fase 4 con r=2048** (1,024 B/token, 20×), llevando
las palancas ganadoras (mu+pesos+extra) también a ese codec — no medido
aún en r=2048, es el primer paso barato de fase 4 — y correr ahí la
puerta de verdad (aguja ES/EN, bench-mini, KL con decode integrado).
r=1024 queda como variante 40× documentada si la puerta de fase 4
resulta más benigna que el proxy.

## Estado

404 pausado solo para corridas GPU y volcado fork; restaurado y
verificado al cierre (loaded, n_ctx 65536, 15,167 MiB/P100).
Scripts: `phase3e_extract_wo.py`, `phase3e_rescue.py`,
`phase3e_dump_driver.py`, `phase3e_stage_a.sh`, `phase3e_stage_b.sh`;
métricas `phase3e_*.json`. Commits en kvbits-pascal (ver git log).
