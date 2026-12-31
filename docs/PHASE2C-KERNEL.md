# KVBits-Pascal — Fase 2c: ¿otra iteración de kernel antes de fase 3? (2026-12-30)

pidió (02:38 CST) revisar la posibilidad de otra iteración de kernel
(pre-desempaquetar Z por chunk a smem, más salidas por lane) antes de
fase 3. Regla acordada: medir primero, implementar lo que prometa,
dejarlo solo si pasa la misma puerta de corrección y gana en microbench.
404 pausado solo para corridas GPU y levantado al terminar. Kernel 2b
(`online_sm60_v2.cu`) intacto como baseline; variante en
`online_sm60_v3.cu`.

**Umbral fijado antes de medir:** una variante se queda solo si gana
≥10% a S=32768 en la ruta completa sin perder a S corto (1024/4096
dentro de ~2%) y pasa la puerta de corrección idéntica a fase 2/2b
(sintético 27 casos cos ≥ 0.999, rel L2 ≤ 0.02; modelo ES/EN vs
referencia top-1 ≥ 30/32, KL ≤ 0.01). Si ninguna idea promete eso con
evidencia, la respuesta válida es no forzar código y pasar a fase 3.

## Evaluación con números (antes de código grande)

Geometría 2b: R2=768, tile BT=32 tokens, BH=16 cabezas/CTA, 12 warps,
splits=28 → grid 2×28=56 bloques = 56 SM de la P100, 1 bloque/SM
(smem 46,720 B de 48 KiB). A 32K: fused ≈1.53 ms/capa, ruta completa
1.648; ablación 2b: score 0.78, value 0.61, staging QT 0.23, carga de
tile 0.18, resto ~0.20 ms (suma de ablaciones, no partición exacta).
FLOPs score+value ≈ 2×32 cabezas×32768×1536 MAC = 3.2 GMAC/capa;
a 1.53 ms son ~4.2 TFLOP/s fp16, ~20% del pico GP100: no es techo de
HFMA2, es mezcla de instrucciones. Tráfico de códigos: 2 grupos de
cabezas × 32768×768 B = 50 MB/capa → 33 GB/s, lejos de HBM2. El cuello
es instrucciones: desempaquetar, cargas smem y HFMA2 en proporciones
comparables.

Conteo por lane y tile (32 tokens), kernel 2b:
- Score: 16 salidas (4 filas × 4 cabezas), 32 pair-steps de su warp
  (64 byte-cols): 1024 HFMA2, 128 `unpack_u16` (4 filas × 32 steps),
  128 LDS.16 de Z, 256 LDS.32 de QT_smem.
- Value: 4 cabezas × 16 vars, 32 tokens: 1024 HFMA2, 128 `unpack_u16`
  (2 gh × 2 pr × 32 t), 64 LDS.32 de Z, 128 LDS.16 de P_smem.
- `unpack_u16` ≈ 6-8 instrucciones enteras (2 PRMT/máscaras/OR + 2 HSUB2
  vía spread): 256 unpacks/lane/tile ≈ 1.5-2k instrucciones simples,
  del mismo orden que los 2048 HFMA2. Ahí está la carne de ambas ideas.
- Duplicación: cada byte del tile se desempaqueta 4× en score (un
  grupo tgp por cada 4 cabezas, mismas filas) y 4× en value (4 cabezas
  por lane, mismos bytes): 8× en total sobre los 24,576 B del tile.

### (a) Pre-desempaquetar Z por chunk a smem
- Techo: eliminar hasta ~7/8 de los unpacks (desempaquetar una vez por
  byte en vez de 8). Pero el tile desempaquetado completo no cabe:
  32×1536 vars × 2 B = 98 KB > 48 KiB. Por chunk de 96 byte-cols
  (el chunk actual de QT): 32×96×4 B (lo+hi half2) = 12 KB, que solo
  cabe aliasando S_red (13 KB, libre durante score) — y en value habría
  que re-desempaquetar por chunk otra vez o reordenar value a
  chunk-externo/token-interno con flush por chunk.
- Costo: stores smem del chunk (8 unpacks + 16 STS.32 por thread),
  lecturas half2 en vez de LDS.16+unpack (score: 32 LDS.32 vs 16
  LDS.16+16 unpack por chunk/lane; value parecido), barreras extra
  por chunk (8 chunks × 2 fases), y presión sobre el aliasing que ya
  sostiene QT/alpha/P. Riesgo numérico: nulo si el desempaquetado es
  el mismo spread (valores idénticos); riesgo de ocupación: smem ya
  está a 46,720/49,152 B, cualquier buffer nuevo exige alias perfecto.
- Veredicto previo: techo real pero implementación invasiva y con
  tráfico smem extra que se come parte de la ganancia; solo si la
  ablación «sin unpack» muestra un techo grande y (b) no lo captura.

### (b) Más salidas por lane (más cabezas por unpack)
- Score 2 filas × 8 cabezas (16 salidas, mismos acc/HFMA2): unpacks
  128→64/lane/tile, LDS.16 Z 128→64, a cambio LDS.32 QT 256→512
  (broadcast entre lanes del mismo tgp: 2 direcciones distintas por
  instrucción). RoPE/cst sobre 8 cabezas × 2 filas: mismo total.
- Value 8 cabezas × 8 vars (mismos vacc/u_acc/HFMA2): unpacks
  128→64, LDS.32 Z 64→32, a cambio LDS.16 P 128→256 (broadcast).
- Registros: acc/vacc/u_acc idénticos en cuenta; smem idéntica;
  ocupación idéntica. Riesgo numérico: score acumula igual por salida
  (mismo orden de chunks); value igual por var (misma escala 1024,
  flush cada 4 tokens); solo cambia qué lane posee cada salida.
  La reducción S_red y el epílogo U cambian de mapeo, no de matemática.
- Techo: captura la mitad de los unpacks (duplicación 4×→2× en cada
  GEMM) sin tráfico smem nuevo neto grande. Si «sin unpack» da X% de
  techo, (b) debería capturar ~X/2 menos el coste de las cargas
  QT/P extra.

### Medición que decide (ablación techo, timing-only)
Builds de `online_sm60_v3.cu` (copia de v2) con
`PHASE2C_ABLATE_NO_UNPACK_SCORE` / `_VALUE` / ambos: el unpack se
sustituye por los bits crudos (semántica falsa a propósito, solo
timing, nunca corrección). Fused solo, S=32768, splits=28, mismo
harness `phase2b_ablate_bench.py`. Si ambos-sin-unpack gana <10% en
fused, ninguna de las dos ideas puede pasar el umbral en ruta completa
y se cierra 2c sin código nuevo. Si el techo es grande, se implementa
(b) primero y se re-mide el unpack residual sobre la variante.

## Ablación techo [medido 2026-12-30, test-machine, una P100 150 W, 404 pausado]

Fused solo, S=32768, splits=28, `phase2b_ablate_bench.py`, builds
timing-only de `online_sm60_v3.cu` (copia de v2):

| build | fused ms | vs base |
|---|---|---|
| base v3 (=v2) | 1.528 / 1.540 (repetición) | — |
| sin unpack score | 1.447 | −5.3% |
| sin unpack value | 1.241 | −18.8% |
| sin unpack ambos | 1.163 / 1.164 (repetición) | −24.0% |

Lectura: el techo es grande y está en value, no en score (el unpack de
score se solapa con cargas QT/HFMA2; el de value va en el camino
crítico del loop por token). Eliminar todo el unpack daría −24% en
fused ≈ −22% en ruta completa: muy por encima del umbral del 10%.
La idea (b) puede capturar la mayor parte sin tocar smem, y en value
se puede ir más lejos que 8 cabezas: **16 cabezas × 4 vars por lane**
(un solo `unpack_u16` por token en vez de 4, mismos vacc/u_acc/HFMA2,
a cambio 16 LDS.16 de P_smem por token, broadcast entre lanes).
En score, 2 filas × 8 cabezas (unpack a la mitad, QT LDS al doble).
La idea (a) queda en reserva: solo si tras (b) el unpack residual
todavía promete ≥10% adicional, porque su coste smem/barreras es el
mayor y su techo restante tras (b) sería ~1/4 del de value + 1/2 del
de score ≈ 7% de fused antes de pagar su tráfico extra.

## Implementación (b) en `online_sm60_v3.cu`
- Score: lane = 2 filas {gid, gid+16} × 8 cabezas {tgp*8..+7},
  gid=lane>>1 (0..15), tgp=lane&1. acc[2][8], s_acc[2][8]; RoPE y cst
  sobre las 8 cabezas; escritura S_red[warp][fila][cabeza] directa.
- Value: lane = 16 cabezas × 4 vars de las byte-cols {lane*2, lane*2+1}
  de su warp (lo vars c,c+1; hi vars R2+c,R2+c+1). vacc[16][2],
  u_acc[16][2][2]; escala 1024 y flush cada 4 tokens intactos;
  epílogo float2 por cabeza. Rescale sobre las 16 cabezas.
- Sin cambios: smem, tile load, QT staging, softmax, aux kernels, ABI.
  Mismo orden de acumulación por salida que 2b (score por chunks de
  4 pair-steps; value por token con flush cada 4): la matemática por
  salida no cambia, solo qué lane la posee.

## Resultados [medido 2026-12-30, test-machine, una P100 150 W, 404 pausado]

Primer re-mapeo solo (score 2×8, value 16×4): fused 1.529-1.535 ms,
≈2b (1.534): las cargas QT/P extra se comieron el unpack ahorrado.
Sintético PASS 27/27 (mapeo correcto). Recorte de cargas encima:
score QT float4/cabeza/chunk con zlo/zhi en registros y Z en uint32;
value vacc sobre pares de cabezas con Pt_smem[t][head] (8 LDS.32/token).
Build r192: 168 registros, spill 188/184 B, smem 46,720 B.
Fused: 1.314-1.344 ms vs 2b 1.534 (−13% aprox; deriva entre sesiones
1.31-1.34, el A/B del microbench en la misma sesión manda).
Barrido maxrregcount {160,176,208,255}: 1.375-1.381, peor que 192.

Corrección (puerta idéntica, build final):
- Sintético 27/27 PASS, coseno 1.000000, rel L2 ≤ 7e-4 (como 2b).
- Modelo ES/EN vs referencia: top-1 ES 0.969, EN 1.000, KL 1e-5
  (idéntico a 2b); vs exacto ES 0.844, EN 0.969. PASS.

Microbench (mediana 5×20, sintético declarado, splits=28; repetición
independiente de v3 dentro de ~1%):

| S | 2b v2 | 2c v3 | exacto SDPA | v3 vs 2b | v3 vs exacto |
|---|---|---|---|---|---|
| 1024 | 0.178 | 0.159 | 0.338 | +10.5% | 2.12× |
| 4096 | 0.322 | 0.283 | 1.208 | +12.1% | 4.26× |
| 32768 | 1.663 | 1.431 | 9.406 | +13.9% | 6.57× |
| 65536 | 3.135 | 2.712 | 18.804 | +13.5% | 6.93× |

ms/capa; ×36 solo atención a 32K: 51.5 ms/tok (2b: 59.9); ×10 capas
(extrapolación Qwen4, hipótesis por geometría distinta): 14.3 ms/tok
a 32K, 27.1 a 64K, 1.6 a 1K. Splits 14/56 peores que 28 en todo S.

Residual y por qué no (a): ablación sin-unpack sobre v3: fused
1.107 vs 1.318 (−16% techo si el unpack fuera gratis). Pero
pre-desempaquetar por chunk no lo hace gratis: desempaquetar
cooperativamente en score y otra vez en value son 64 unpacks/lane/tile
contra los 96 actuales (score 64 + value 32), pagando ~128 STS.32,
cargas half2 extra y 16 barreras más por tile; el tile desempaquetado
completo (98 KB) no cabe en smem para reusarlo entre score y value.
Instrucciones netas: peor o empate. Idea extra probada y descartada
con ablación: quitar los HSUB2 del centrado −8 (plegarlo en
cst/finalize) no gana nada (1.344 vs 1.341): el coste del unpack es
PRMT/máscaras/dependencia, no la resta.

### Veredicto puerta fase 2c
La variante (b) se queda: pasa la misma corrección que 2b y gana
10.5-13.9% en ruta completa en todo S, sobre el umbral del 10% fijado
antes de medir, sin perder a contexto corto. La idea (a) no promete
ganancia material tras (b) por el conteo de arriba: no se implementa.
Lo que queda sobre la mesa es el techo teórico del unpack residual
(−16% fused si fuera gratis, inalcanzable con smem de 48 KiB) y el
propio HFMA2. **Recomendación: cerrar el kernel aquí y pasar a fase 3
(codec Qwen4)**; si Qwen4 (10 capas de atención, 2 cabezas KV,
head_dim 256) mantiene geometría por capa parecida, la atención a 32K
sería ~14 ms/token con estos números — hipótesis que fase 3 debe medir,
no promesa.
