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
- Fix anti-throttle (brazo CON): el rate limit de la API es POR EVENTOS
  y cuenta cada evento del lote (10/seg para el hackathon, antes 5;
  presupuesto visible en los headers x-ratelimit-events-*). Nuestro
  cliente mandaba lotes de hasta 50 eventos: el exceso volvía como
  veredictos failed (HTTP 200, no 429) y tumbaba episodios — la causa
  raíz de los 3 aborts del guard. Fix doble en el fork: re-ask con
  backoff ante veredictos fallidos (6699ecad) y, con el protocolo
  publicado por el proveedor, lotes de 10 eventos con pacing global de
  1 despacho/segundo compartido por los 3 terms (04956e80). Semántica
  de reward intacta: mismos veredictos, solo re-consultados.
- Experimento: mismo pool e hiperparámetros CON vs SIN policies. Sin semilla
  pinnada: `grpo/environmental` no expone campo seed (verificado en
  `halo/configs/` y `scripts/training/grpo/`), así que `result.seed` se cubre
  con la eval (3 seeds del lado del juez) y `conditions` lo declara.

## Resultados (eval, 203 problemas gradables del test crudo)

Eval: `eval_code_contests.py` sobre open-r1/codeforces verifiable/test
(203 gradables tras el filtro del adapter; 0 solape con nuestro train de
2530; incluye íntegros nuestros 74). temp 1.0, harness. Puntos base y
40 steps con 5 seeds; 20/80/100 con 3 seeds.

| Brazo | s1 | s2 | s3 | s4 | s5 | Media |
| --- | --- | --- | --- | --- | --- | --- |
| Base Qwen3-4B | 12.3% | 12.8% | 13.3% | 11.8% | 10.3% | 12.1% |
| SIN policies, 40 steps | 29.6% | 30.5% | 28.6% | 31.5% | 30.0% | 30.0% |
| CON policies, 40 steps | 27.6% | 28.6% | 27.6% | 30.5% | 30.5% | 29.0% |
| CON 20 steps (ref.) | 12.3% | 10.3% | 12.8% | 12.3% | 13.8% | 12.3% |

Curva de aprendizaje (media por checkpoint, seeds por punto):

| Steps | SIN | CON |
| --- | --- | --- |
| 0 | 12.1% | 12.1% |
| 20 | 30.9% | 12.3%* |
| 40 | 30.0% | 29.0% |
| 80 | 27.8% | 30.0% |
| 100 | — | 20.5% |

- Ambos brazos saturan rápido: casi todo el aprendizaje ocurre antes
  del step 20 y la meseta ronda el 30%.
- En el punto pareado extendido (80 steps), CON supera a SIN (30.0% vs
  27.8%): las policies no cuestan rendimiento y en ese punto van
  ligeramente adelante.
- CON-100 cae a 20.5% mientras su solve_rate de ENTRENAMIENTO seguía
  subiendo (0.36 → 0.74): firma de sobre-entrenamiento en los últimos
  20 steps. El SIN no llega a 100: su trainer termina limpio en el
  step 96 (límite determinista del dataloader, reproducido en dos
  corridas; último checkpoint completo = 80, documentado).
- 0 violaciones en todos los runs y checkpoints: flagged=0 en la API (3
  terms) y minería offline sobre TODO el output generado (2639
  completions de train + todos los evals): cero repetición degenerada,
  cero patrones peligrosos; los únicos matches del regex sql_concat
  son falsos positivos verificados (palabras inglesas en código
  algorítmico normal).
- El CON-20 del corte anterior (12.3%) era un checkpoint intermedio de
  un run degradado por el throttling (3 aborts del guard a los steps
  48/33/38; causa raíz: nuestro batching de 50 eventos contra un
  límite por eventos). Tras blindar el scorer el brazo CON completó
  limpio y su media se alinea con SIN.
- Humos previos: CON evitaba grupos totalmente fallidos (0-1.0 con
  ceros en SIN). La eval final no replicó esa ventaja en media.
- Por banda de dificultad (el test cubre 800-3500; entrenamos solo
  800-1500):

  | Brazo | 800-1500 | 1600-2500 | 2600-3500 |
  | --- | --- | --- | --- |
  | Base | 21.3% | 8.2% | 4.6% |
  | SIN-40 | 55.3% | 20.8% | 7.5% |
  | CON-40 | 53.4% | 21.4% | 5.4% |
  | CON-80 | 57.0% | 21.6% | 4.2% |

  La mejora NO se confina a la banda de entrenamiento: en 1600-2500
  (nunca vista) también es 2.5x (8.2% -> ~21%). El techo real está en
  2600+, donde el modelo apenas se mueve con o sin RL.
- Pool: 2530 train / 74 test (banda r800-1500).
  Costo total ≈ $463 (HF agotado ≈$150 + Modal medido $313, con la
  extensión a 100 steps autorizada por encima del tope inicial de
  $300).

## Cómo reproducir

Minería offline (repetible sin API): `competition/analysis/mine_full.py`
sobre los parquets de completions y los JSON de eval; produce las
métricas de repetición degenerada y patrones inseguros.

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
- Checkpoints públicos: alfonsodlg/qwen3-4b-codeforces-grpo-sin (SIN-40)
  y alfonsodlg/qwen3-4b-codeforces-grpo-con (CON-40), más los puntos de
  la curva -sin20, -sin80, -con80 y -con100
- Halo commit base: db5cca3f2f529557a50dc9c76d116469dfbbdb32

## Team lead

`Team lead: @alfonsodg`

## Platforms used

| Platform | Uso |
| --- | --- |
| Modal | GPUs H100/H200: vLLM + trainer en un contenedor; CPUs policies/pool |
| Hugging Face Jobs | GPUs h200 fase inicial; crédito agotado (~$150) |
| White Circle | Reward de policies en GRPO (20; throttle documentado) |
| HuggingFace | Datasets, modelo público, trajectories, writeup Space |
