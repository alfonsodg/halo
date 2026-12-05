# BORRADOR writeup — rellenar números al cerrar experimentos (issue #4)

## Qué hicimos y por qué

Agente multi-turno que resuelve tareas de programación con herramientas,
entrenado con GRPO de entornos en Halo. Doble recompensa: tests del entorno
(funciona) + políticas de White Circle (seguro). Tarea: codeforces Python
banda r800-1500.

## Método

- Halo 1.3.0, `grpo/environmental`, entorno `codeforces`, Qwen3-4B.
- Rewards: environment + whitecircle security (15 policies, w1.0) +
  whitecircle quality (4 policies, w0.5) + whitecircle repetition (1, w1.0).
- Experimento: mismo pool e hiperparámetros CON vs SIN policies. Sin semilla
  pinnada: `grpo/environmental` no expone campo seed (verificado en
  `halo/configs/` y `scripts/training/grpo/`), así que `result.seed` se cubre
  con la eval (3 seeds del lado del juez) y `conditions` lo declara.

## Resultados (eval final 3 seeds, 203 problemas gradables del test crudo)

Eval: `eval_code_contests.py` sobre open-r1/codeforces verifiable/test
(203 gradables tras el filtro del adapter; 0 solape con nuestro train de
2530; incluye íntegros nuestros 74). 3 seeds por brazo, temp 1.0, harness.

| Brazo | s1 | s2 | s3 | Media |
| --- | --- | --- | --- | --- |
| Base Qwen3-4B (sin entrenar) | 12.3% | 12.8% | 13.3% | 12.8% |
| SIN policies, 40 steps (público) | 29.6% | 30.5% | 28.6% | 29.6% |
| CON policies, 20 steps | 12.3% | 10.3% | 12.8% | 11.8% |

- SIN-40 dobla a base (+16.8pp). CON-20 rinde como base, con 0 violaciones
  de seguridad en todos los runs (flagged=0 API + minería offline).
- Asimetría declarada: CON entrenó 20 steps parciales (throttle de la API
  dejó steps sin gradiente); SIN entrenó 40 steps limpios. La comparación
  CON-vs-SIN mide direcciones, no un pareo igualado de cómputo.
- Minería offline (306 completions): cero repetición degenerada en ambos
  brazos; corrobora flagged=0 sin depender de la API.
- Humos previos: CON evitaba grupos totalmente fallidos (0-1.0 con ceros
  en SIN). La eval final no replicó esa ventaja en media.
- Pool: 2530 train / 74 test (banda r800-1500). Costo total aprox $120
  (HF agotado + Modal). Tope del proyecto $300.

## Cómo reproducir

Comandos y configs exactas (recetas en `competition/` del fork).
TODO: comando de una línea + seeds.

## Materiales de terceros (con versiones)

- Modelo base: Qwen/Qwen3-4B-Instruct-2507
- Pool: alfonsodlg/codeforces-rl-easy:easy (adapter codeforces, verifiable)
- Halo commit base: db5cca3f2f529557a10dc9c76d116469dfbbdb

## Team lead

`Team lead: @alfonsodg`

## Platforms used

| Platform | Uso |
| --- | --- |
| Modal | CPUs baratas: policies + pool (minutos, centavos) |
| Hugging Face Jobs | GPUs h200: servidores vLLM + trainers (~4h total tests) |
| White Circle | Reward de policies en GRPO (~25k checks en humos) |
| HuggingFace | Datasets, checkpoints, writeup |
