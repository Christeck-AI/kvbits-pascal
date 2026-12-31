# Fase 4B iteración-b — bench-mini + iterar codec en casa (2026-12-30)

Autorización 18:02 CST: «Si puedes operar cualquier bench cuando sea
necesario. Y si puerta b ahorita». Nota de nombres: los scripts de la puerta
de fase 4 ya usaban prefijo phase4b_*; esta iteración usa phase4c_* para no
pisar resultados. Acta = este archivo.

Baseline fase 4 (r=2048, sinks4/ventana128): aguja retención total 0.954
(EN 0.966, ES 0.941), KL/top1 degrada con contexto. Vara puerta ≥0.98
media, ninguna familia <0.95, bench-mini ≥0.98 y ningún idioma cae >3
puntos, top1 TF ≥0.95 a 4k/16k (PHASE3-CODEC §6).

**Material, declarado antes de correr:** una variante acerca materialmente
si en puerta completa retención total ≥0.975 o ES ≥0.97 (contra 0.954/0.941
baseline). Si ninguna, se cierra evidencia y se recomienda heal nube (ruta B)
vs publicar, con qué falta para cada una.

Bench-mini real (christeck-bench-mini): standard nivel 1 = 30 tareas de
código, prompts en inglés — no hay mitad ES en el bench tal cual; se corre
sin traducir (traducirlo sería otro bench) y el eje ES/EN lo mandan
aguja/KL. Generación fork temp0 max8192 pareada exacto vs r2048; puntaje
con tests ocultos minilib (node/cpp/sql en VM, java on the test machine: the test machine no tiene
node, la VM no tiene java — declarado).

Cribado variantes (una variable a la vez, aguja subset exploratorio
declarado n=20/celda idx<5 en celdas falladas EN8k/ES32k/ES64k, prompts
pareados con fase 4; baseline subset extraído de phase4b_needle_r2048):
ventana512, sinks32, r=4096, r2048+calibración extra (calib3), r2048
alpha-r1024. Mejor variante → puerta completa aguja n=40/celda + KL 4k/16k.

Memoria por variante (lógico, 10 capas): código r2048 1,024 B/tok,
r4096 2,048 B/tok; exacto sinks+ventana = (sinks+ventana)×20,480 B fijos
(4+128=2.70 MB; 4+512=10.56 MB; 32+128=3.28 MB). Amortizado a 32k/64k
se calcula en resultados.

## Resultados (medidos 2026-12-30/31, test-machine, fork temp0)

### Bench-mini standard 30 tareas (exacto vs codec, pareado)
Exacto **27/30** (464 s, mediana 1,329 tok gen, 0 length).
r2048 **21/30, retención 0.778** (1,044 s, mediana 2,585 tok, 3 length) —
NO pasa bench ≥0.98. Mejor variante r4096+sinks32 **27/30, retención
1.000** (881 s, mediana 1,269 tok, 1 length). Puntaje: node/cpp/sql en VM
(clang++→g++ shim declarado), java on the test machine (javac vía módulo jdk.compiler).

### Cribado aguja subset n=20/celda EN8k/ES32k/ES64k (exacto subset 1.000)
| variante | EN8k | ES32k | ES64k | media |
|---|---|---|---|---|
| base r2048 s4/w128 | 0.850 | 1.000 | 0.850 | 0.900 |
| ventana512 | 0.900 | 0.988 | 0.725 | 0.871 ✗ |
| sinks32 | 0.950 | 1.000 | 0.875 | 0.942 ✓ |
| r2048+calib extra (proxy cos 0.9784) | 1.000 | 1.000 | 0.625 | 0.875 ✗ |
| r2048 alpha-r1024 (proxy 0.9779) | 1.000 | 1.000 | 0.688 | 0.896 ✗ |
| r4096 (proxy cos 0.9897 err 0.132) | 1.000 | 1.000 | 0.900 | 0.967 ✓ |
| **r4096+sinks32 (combinado ganadoras)** | 1.000 | 1.000 | 1.000 | **1.000** |

ES64 subset pareado replicando márgenes fase 4 (s idx<3 margen1024,
s idx≥3/vt margen3072; sin esto prompts >65,536 dan 400).

### Puerta completa mejor variante r4096+sinks32 (aguja n=40/celda)
Retención total **0.967** (exacto 0.9875 → combo 0.9552): **ES 1.006**
(0.9896 vs 0.9833), **EN 0.929** (0.9208 vs 0.9917). Celdas combo:
EN8k 1.000, EN32k 0.975, EN64k 0.788, ES8k 1.000, ES32k 1.000,
ES64k 0.969. Familias retención: en-mv 0.817 (<0.95 ✗), en-s 0.933,
en-vt 0.966, en-mk 1.000, ES todas ≥0.992. Fallos combo 14, todos
finish=length a 64k (bucles de razonamiento agotan cap 160; exacto 1,
r2048 10) — concentrados EN64k mv/s/vt idx≥5, fuera del subset.
KL/top1 TF combo vs r2048: ES4k 0.063/0.938 (0.267/0.813), ES16k
0.704/0.750 (2.451/0.500), EN4k 0.057/0.938 (0.195/0.813), EN16k
0.645/0.750 (1.659/0.625). Mejora grande, top1 ≥0.95 sigue sin pasar.

Memoria combo: código 2,048 B/tok + sinks32/ventana128 exactos
3.28 MB fijos → amortizado 2,150 B/tok a 32k, 2,098 a 64k
(9.5–9.8× vs 20,480 exacto; por tarjeta en fork, códigos duplicados
como fase 4). r2048+sinks32: 1,126/1,074 B/tok amortizado.

## Veredicto
**Puerta completa NO PASA** (retención 0.967 <0.98, EN 0.929,
en-mv 0.817 <0.95, top1 16k 0.75 <0.95), pese a bench-mini 1.000 y
ES aguja 1.006. Material según umbral declarado: sí por ES (≥0.97),
no por total (0.967 <0.975). Iterar en casa cerró la brecha ES/bench
a 10×; el bloqueo residual es bucles EN64k + KL 16k sin heal.
Siguiente paso decisión: (a) heal ruta B nube (costeada
PHASE3-CODEC: portar heal + 2–6 h GPU H200 + alquiler) si quiere
puerta completa/20×; (b) publicar lo aprendido con variante
r4096+sinks32 10× documentada (falta: repo limpio, licencia MITNC
atribución, acta pública); integrar kernel en atención sparse q4e
(fase 5) solo si un codec pasa puerta o acepta 10× tal cual.

404 producción restaurado y verificado tras cada stage (loaded,
n_ctx 65536, 15,167 MiB/P100). Commits: 726acaa, ee82ed0, 62820d3
+ cierre. Resultados phase4c_*.jsonl/json on the test machine, copias bench/acta local.
