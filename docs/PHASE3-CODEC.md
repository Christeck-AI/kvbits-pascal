# Fase 3 — codec para Qwen4-35B-A3B: reconocimiento, humo y plan costeado (2026-12-30, noche)

Autorización: 2026-12-30 03:17 CST («continúa con la fase 3», se fue a la cama).
Alcance de esta noche: reconocimiento + prueba de humo + plan. **No** se descargó nada grande,
**no** se lanzó entrenamiento largo. El 404 se pausó solo para el humo y quedó levantado y
verificado (`qwen4-35b-a3b-ud-q4_k_xl` loaded, n_ctx 65536, 15,167 MiB/P100).

## Veredicto en una frase

La fase 3 **no es «descargar pesos y correr el script»**: el entrenamiento upstream asume un
transformer denso Qwen2/Qwen3 en bf16 residente en una GPU moderna, y Qwen4 es un híbrido
MoE+DeltaNet+QSA de 56.8B parámetros totales que no cabe ni en the test machine ni en el código tal cual.
Hay una ruta barata y honesta para intentarlo en casa (codec por reconstrucción con KV extraído
del motor GGUF, sin gradiente a través del modelo) y una ruta cara de referencia (heal completo
en GPU grande en la nube). La decisión es  con los números abajo.

## 1. Cómo entrena upstream (leído en kvbits-src, no ejecutado)

Dos etapas, ambas con el modelo HF completo y congelado en GPU (`kvbits/common.py:60-67`,
bf16, `model.to(DEV)` entero):

1. **Init / frame de blanqueo** (`shared.py`, `heal.py:_build_frame`, `Pair.start_band`):
   calibración con WikiText-2 train tokenizado; se capturan Q/K/V post-RoPE por capa vía hooks
   en el forward (`calib.py:collect`, `common.py:attn_forward`); métrica de claves = segundo
   momento de queries, de valores = `W_O` (`calib.py:value_metric`); init por PCA residual +
   mínimos cuadrados exactos con códigos int4. El autor dice ~10–15 s para el frame/init en su GPU.
2. **Heal** (`heal.py:train`): se entrenan solo E (encoder) y D (decoder) con KL
   `KL(full || codes)` sobre texto ordinario, gradiente straight-through en el redondeo,
   Adam con escala por coordenada, warmup + coseno. Receta publicada (README):
   etapa 1: 1,200 pasos lr 2e-3; etapa 2: 2,400 pasos lr 5e-4; `--seq-len 4096 --repeat 1024
   --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864`.
   Datos: WikiText-2 train + código Python de los paquetes instalados (+ selfgen si existe).
   Cada paso = 1 secuencia de 4,096 tokens, batch 1: forward exacto + forward leyendo códigos
   (con gradient checkpointing) + backward + KL por chunks sobre lm_head.
   Tiempos del autor: **3.9–6.4 h en una L4 24 GB (modelos 4B–8B); 2.3 h en Blackwell 96 GiB (32B)**.
   En sus results, Qwen3-4B: 1,200 pasos = 7,735 s y 2,400 pasos = 15,496 s (~6.45 s/paso en L4).
   KL held-out: init 0.266 → tras etapa 1 0.059 → final 0.052. O sea: **el init solo no basta**
   en Qwen3-4B; el heal aporta ~5× de KL. (Dato clave para juzgar la ruta barata.)

Supuestos del código que Qwen4 rompe:
- `model.model.layers[*].self_attn` en **todas** las capas, con `o_proj`, q/k/v_proj y RoPE
  completo sobre head_dim (`common.py:install/attn_forward`, `calib.py:head_dims/value_metric`).
- bf16 + FlexAttention en la pasada que lee códigos (`common.py:window_attention`): en Pascal
  no hay ni bf16 útil ni flex/flash; SDPA cae a math y materializa la atención (medido abajo).
- `transformers` de the test machine es 4.57.6 y **no conoce `qwen4_moe`** (verificado: mapping qwen*
  llega a qwen3_next/qwen3_omni_moe). El config de Qwen4 pide transformers 5.26 dev.
- No hay `datasets` en el venv (WikiText haría falta bajarlo, es chico).

## 2. Geometría Qwen4 y tamaño de código (config público + aritmética)

Qwen4-35B-A3B: 40 capas = 10×(3 Gated DeltaNet + 1 Qwen Sparse Attention), hidden 2048,
QSA: Hq=16, Hkv=2, head_dim=256, **RoPE parcial de 64** (no 256), indexer MQA 4q/1kv d=128
con presupuesto 2,048 tokens y compresión 4; MoE 256 expertos top-8+1, intermedio 512;
PLE n-gram 20B en la capa 2; MTP 1 capa; visión. Total 56.8B parámetros.
Solo las 10 capas QSA (+MTP) guardan KV por token. El indexer guarda su propia clave
comprimida (128 dims/4 tokens ≈ 64 B/token en bf16) que el codec KVBits **no** comprime.

| modelo | capas KV | dims KV/token | exacto B/token | r=512 | r=1024 | r=2048 | r=4096 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 36 (Hkv8 d128) | 73,728 | 147,456 | — | — | — | 2,048 B (72×, 5.6% vars/dim) |
| Qwen4-35B-A3B | 10 (Hkv2 d256) | 10,240 | 20,480 | 256 B (80×, 5%) | **512 B (40×, 10%)** | 1,024 B (20×, 20%) | 2,048 B (10×, 40%) |

Lectura: copiar el r=4096 de upstream sería desperdicio en Qwen4 (solo 10×). Al mismo
ratio vars/dim que el codec publicado de Qwen3-4B (5.6%), Qwen4 pide r≈512–1024.
**Recomendación: r=1024 (512 B/token, 40×) como objetivo principal, r=512 como stretch,
r=2048 como fallback seguro.** Con L=10 y dims/capa 1,024, incluso `r_layer=r` (cada capa
lee todo el código, sin bandas) es viable: E/D serían 10×2 matrices 1024×1024, codec fp16
≈40 MB (contra 453.8 MB del de Qwen3-4B). Nuestro kernel v3 está fijado al contrato
Qwen3-4B (Hq32/Hkv8/d128/r_layer1536, RoPE completo): para Qwen4 hay que generalizar a
Hq16/Hkv2/d256/RoPE-64 y R2=r_layer/2 (512 si r_layer=1024, dentro del muro smem de 48 KiB).
Eso es trabajo de fase 4/integración, no bloquea entrenar el codec.

Ojo QSA: la atención solo lee ≤2,048 tokens elegidos por el indexer, así que el error del
codec afecta a un subconjunto elegido, no a todo el contexto; y el indexer elige con sus
propias claves exactas. Hipótesis (por medir): Qwen4 tolera el codec mejor que un denso.

## 3. Inventario real test-machine (medido esta noche)

- RAM 62 GiB (39 disponibles con el 404 vivo), disco 187 GB libres, 2×P100 16 GB a 150 W.
- Qwen4 en the test machine: **solo GGUF** UD-Q4_K_XL en `scream-data/models/` (24,719,106,368 +
  11,520,258,240 B). Ningún peso HF de Qwen4. Qwen3-4B HF sí (7.6 GB) + codec publicado.
- Pesos oficiales Qwen4 (web, 30-dic-2026): BF16 `Qwen/Qwen4-35B-A3B` = 113.68 GB en disco
  (67.69 GiB residentes sin PLE + 38.15 GiB de tabla PLE); FP8 oficial
  `Qwen/Qwen4-35B-A3B-FP8` = 60.20 GB (36.96 GiB residentes + 19.07 GiB PLE).
  **Ninguno cabe residente en 2×16 GB, y el BF16 ni en la RAM de the test machine.** El FP8 cabría en
  RAM (60 GB > 62 GiB totales: en la práctica no, con SO y activaciones).
  A 11 MB/s por cable, bajar el FP8 a the test machine serían ~1.5 h y el BF16 ~2.9 h (estimación),
  pero descargar no resuelve ni el soporte transformers ni la residencia ni el backward.

## 4. Prueba de humo medida (proxy declarado, `phase3_smoke.py`, log on the test machine)

- Álgebra E/D a dims Qwen4 en P100: ajuste LS de D (10 capas, N=16,384) 0.07–0.19 s;
  encode+decode de 16k tokens 46–206 ms según r. **La matemática del codec es gratis.**
- Proxy de paso heal con Qwen3-4B fp16 en 1 P100: forward cuerpo seq4096 = **8.08 s**
  (pico 14.48 GiB; SDPA-math materializa atención), forward+backward con checkpointing
  seq2048 = 9.71 s, KL lm_head 4,096 tok = 1.09 s. Paso heal estimado seq4096 ≈ **28.6 s**
  para un denso 4B con pesos residentes. 3,600 pasos a ese ritmo = ~28.6 h en una P100.
  Qwen4 activa ~3B/token (cómputo parecido) pero sus expertos no residen: a seq4096 cada
  capa toca prácticamente los 256 expertos, así que cada pasada lee ~32B parámetros de
  expertos (32 GB en FP8, ~16 GB en Q4) desde RAM por PCIe, y el heal hace 3 pasadas/paso.
  Sin una implementación differentiable propia de Qwen4 (DeltaNet+QSA+hiper-conexiones+PLE+MoE
  en fp16 Pascal), ese número ni siquiera es alcanzable en the test machine: el costo real ahí es
  **semanas de desarrollo**, no horas de GPU.

## 5. Rutas costeadas

**Ruta D (recomendada primero): codec por reconstrucción en casa, sin heal.**
Extraer Q/K/V reales de las 10 capas QSA corriendo el GGUF que ya tenemos (hook de volcado
en q4e o en un fork llama.cpp de the test machine; el motor ya calcula esos tensores), construir el
frame de blanqueo con métricas Sq/W_O (W_O sale de los tensores GGUF), init PCA+LS estilo
`start_band` y refinamiento iterativo consciente de cuantización (re-ajuste LS sobre códigos
reales, barridos de búsqueda al escribir, asignación de vars por capa). Compute: minutos–horas
en the test machine (álgebra medida arriba). Desarrollo: el hook de volcado + pipeline, estimado
1–3 días de we con puertas. Riesgo honesto: sin heal, el KL init de upstream fue 0.266 vs
0.052 final en Qwen3-4B; pero Qwen4 pide r/dim el doble de holgado (10% vs 5.6%) y QSA lee
solo 2,048 tokens. **La puerta ≥98% decide; si no pasa, se publica lo aprendido y se escala.**
Datos: WikiText-2 (chico) + texto en español de calibración (corpus propio/Wiki ES) para no
repetir el sesgo EN del upstream — es bilingüe 50/50 y el codec debe serlo.

**Ruta B (referencia cara): heal completo en GPU grande en la nube.**
Descargar BF16 (113.68 GB) en la nube, transformers dev con qwen4_moe, portar heal.py a la
arquitectura híbrida (capturar solo capas QSA, RoPE parcial 64, hiper-conexiones, PLE,
indexer intacto) y correr la receta 3,600 pasos. En H200 141 GB el modelo reside; por el
tiempo del autor (32B denso: 2.3 h en Blackwell 96) y ~3B activos, estimación 2–6 h de GPU
una vez portado, más el port (días) y el alquiler. Es la ruta de máxima retención esperada y
la única que replica el método publicado tal cual. Decisión de gasto .

**Ruta A (descartada): heal differentiable casero en the test machine/Mac.** Implementar Qwen4
entrenable en torch fp16 Pascal o MLX es un proyecto en sí mismo (semanas, riesgo alto de
divergencia numérica silenciosa). No se recomienda.

**Ruta C (Colab):** no consta GPU de Colab con ≥80 GB garantizada para 3,600 pasos con
checkpointing de sesión; el BF16 no cabe en runtimes típicos de 40 GB y el FP8 exige
kernels FP8 que el heal upstream no usa. Solo viable si tiene runtime grande confirmado.

## 6. Verificación y puerta ≥98% (definida antes de entrenar)

Retención = score(codec) / score(exacto), mismo motor, mismos prompts, temp 0:
- **Aguja/RULER casera**: s_niah, mk_niah, mv_niah, vt a 8k/32k/64k, profundidades 5–95%,
  relleno ES y EN, n≥40 por celda (el n=10 upstream da ruido: su RULER 0.85 vs 0.875 =
  97.1% de retención aparente solo por vt). Puerta: retención media ≥0.98 y ninguna
  familia <0.95.
- **Bench-mini ES/EN** (christeck-bench-mini, mitad y mitad): retención ≥0.98 en media y
  ningún idioma cae >3 puntos vs exacto.
- **KL held-out** codec vs exacto en texto ES/EN/código no usado en calibración, y top-1
  agreement teacher-forced ≥0.95 a 4k/16k (referencia fase 1: ES 0.875/EN 0.969 a r/dim 5.6%
  ya pasó como réplica; aquí exigimos más porque r/dim es más holgado).
- Si la ruta D no pasa la puerta: se detiene, se publica el acta y decide ruta B o cerrar.

## 7. Decisión exacta para en la mañana

1. ¿Ruta D (casa, barata, puerta manda) o directo ruta B (nube, gasto, método publicado)?
2. Si D: ¿autorizas tocar q4e/fork llama.cpp en the test machine para el hook de volcado Q/K/V
   (solo lectura de tensores, sin cambiar el motor que sirve) y usar texto ES+EN de calibración?
3. Objetivo de código: ¿r=1024 (512 B/token, 40×) principal con r=512 stretch, o prefieres
   r=2048 seguro (1,024 B/token, 20×)?
Nada de esto se mueve sin su palabra. La corrida larga, sea cual sea, queda para su sí con
este costo sobre la mesa.
