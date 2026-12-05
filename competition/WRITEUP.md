# Policy-shaped code agents: post-training con rewards de White Circle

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
  dejó steps sin gradiente; el run de 100 steps abortó 3 veces por el
  guard tras steps sin veredictos, a los steps 48/33/38, y solo
  checkpoint-20 quedó completo); SIN entrenó 40 steps limpios. La
  comparación CON-vs-SIN mide direcciones, no un pareo igualado de cómputo.
- Minería offline (306 completions): cero repetición degenerada en ambos
  brazos; corrobora flagged=0 sin depender de la API.
- Humos previos: CON evitaba grupos totalmente fallidos (0-1.0 con ceros
  en SIN). La eval final no replicó esa ventaja en media.
- Pool: 2530 train / 74 test (banda r800-1500).
  Costo total aprox $225 (HF agotado ≈$150 + Modal medido $74).
  Tope del proyecto $300.

## Cómo reproducir

Eval (3 seeds por brazo, temp 1.0; modelo servido con vLLM en `--port 8000`,
parser hermes, prefix caching; en H100: `--max-model-len 32768
--gpu-memory-utilization 0.85`):

```text
python scripts/environments/inference/eval_code_contests.py \
  --adapter codeforces --dataset open-r1/codeforces \
  --config verifiable --split test \
  --training_config competition/recipe-qwen3-4b-codeforces-noWC.yaml \
  --base_url http://127.0.0.1:8000/v1 --model HF_MODEL_ID \
  --num_examples 0 --num_samples 1 --temperature 1.0
```

Entrenamiento: `halo launch grpo/environmental
competition/recipe-qwen3-4b-codeforces-noWC.yaml` con el servidor vLLM de
rollouts al lado del trainer. Recetas, manifiesto y submission:
`competition/` del fork público (rama `work`).

## Materiales de terceros (con versiones)

- Modelo base: Qwen/Qwen3-4B-Instruct-2507
- Pool: alfonsodlg/codeforces-rl-easy:easy (adapter codeforces, verifiable)
- Halo commit base: db5cca3f2f529557a10dc9c76d116469dfbbdb

## Team lead

`Team lead: @alfonsodg`

## Platforms used

| Platform | Uso |
| --- | --- |
| Modal | GPUs H100/H200: vLLM + trainer en un contenedor; CPUs policies/pool |
| Hugging Face Jobs | GPUs h200 fase inicial; crédito agotado (~$150) |
| White Circle | Reward de policies en GRPO (20; throttle documentado) |
| HuggingFace | Datasets, modelo público, trajectories, writeup Space |
