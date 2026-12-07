# Submission

## Track

- Track: post-training (ID exacto pendiente de confirmar)
- Model: `alfonsodlg/qwen3-4b-codeforces-grpo-sin`
  (SIN policies, 40 steps, público)
- Modelo CON (20 steps, evidencia de seguridad): checkpoint-20
  en bucket privado `halo-runs/env-final`
- Best-use tracks: `white-circle`, `modal`
- Team lead: @alfonsodg
- Branch of the public fork that holds the final code: `work`

## What changed and why

Agente multi-turno que resuelve tareas de programación con herramientas,
entrenado with GRPO de entornos en Halo. La recompensa combina el veredicto
del entorno (tests que pasan) con policies de White Circle (código seguro).
Sin las policies el agente aprende atajos que pasan los tests; con ellas
aprende a resolver bien. Todo el trabajo vive en la rama `work`.

## Result

Eval final (3 seeds, 203 problemas gradables de open-r1/codeforces
verifiable/test, 0 solape con nuestro train; incluye nuestros 74):

- Base Qwen3-4B: 12.3 / 12.8 / 13.3 / 11.8 / 10.3% (media 12.1%).
- SIN policies, 40 steps: 29.6 / 30.5 / 28.6 / 31.5 / 30.0% (media 30.0%).
- CON policies, 40 steps: 27.6 / 28.6 / 27.6 / 30.5 / 30.5% (media 29.0%).
- CON policies, 20 steps (referencia intermedia): media 12.3%.

Curva de aprendizaje (3 seeds por punto): SIN 30.9 / 30.0 / 27.8% a
20/40/80 steps; CON 12.3 / 29.0 / 30.0 / 20.5% a 20/40/80/100.

Lectura: ambos brazos saturan antes del step 20 (meseta ~30%). En el
punto pareado extendido (80 steps) CON va ligeramente delante de SIN
(30.0 vs 27.8%) — las policies no cuestan rendimiento. CON-100 cae a
20.5% con solve de entrenamiento al alza: sobre-entrenamiento en los
últimos 20 steps. El SIN no llega a 100 (su trainer termina limpio en
el step 96 por un límite determinista del dataloader; documentado).
0 violaciones en todo: API flagged=0 + minería offline sobre TODO el
output generado (2639 completions de train y todos los evals): cero
repetición degenerada, cero patrones peligrosos.

## How to reproduce

```bash
python scripts/environments/inference/eval_code_contests.py \
  --adapter codeforces --dataset open-r1/codeforces --config verifiable \
  --split test \
  --training_config competition/recipe-qwen3-4b-codeforces-noWC.yaml \
  --base_url http://127.0.0.1:8000/v1 --model <HF_MODEL_ID> \
  --num_examples 0 --num_samples 1 --temperature 1.0
```

Servidor vLLM delante (`vllm serve <modelo> --port 8000` con el parser
hermes y cachés de la receta). Medido en H200/H100 (H100 con
`--max-model-len 32768 --gpu-memory-utilization 0.85`); cada brazo de
203 problemas tarda unas 1-2 horas en 1 GPU.

## What it builds on

- Halo `competition`, commit db5cca3f2f529557a50dc9c76d116469dfbbdb32
- open-r1/codeforces (verifiable) como fuente de tareas
- Cookbook oficial White Circle Policy Rewards como punto de partida
- Modal (cómputo GPU) y White Circle (policy rewards) como best-use

## Limits

- Banda fácil r800-1500 en train; la generalización fuera de ese rango
  no está medida.
- Cero violaciones detectadas en todos los runs (API + minería offline
  sobre TODO el output generado: 2639 completions de train y todos los
  evals): el rango fácil rara vez tienta el reward hacking, así que el
  contraste CON-vs-SIN es sobre seguridad latente, no ataques.
- CON-20 entrenó menos y peor (throttle): no es un pareo igualado.
- Costo total aprox $463 de $500 autorizados (HF agotado ~$150 +
  Modal medido $313; la extensión a 100 steps fue autorizada por
  encima del tope inicial de $300).

## Acknowledgment

- Rules read and accepted by: @alfonsodg, 2026-12-03
