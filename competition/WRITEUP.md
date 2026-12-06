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
- Fix anti-throttle (5 dic, brazo CON): la API responde 200 con veredictos
  por-evento en status failed bajo rate-limit, y el SDK no reintenta eso;
  el scorer parcheado re-pregunta la conversación completa (sesión nueva,
  contexto íntegro) con backoff 5/10/20/30/60s antes de declarar fallo
  (fork 6699ecad). Semántica de reward intacta: mismos veredictos, solo
  re-consultados. Checkpoints cada 10 steps + commit de Volume periódico.
- Experimento: mismo pool e hiperparámetros CON vs SIN policies. Sin semilla
  pinnada: `grpo/environmental` no expone campo seed (verificado en
  `halo/configs/` y `scripts/training/grpo/`), así que `result.seed` se cubre
  con la eval (3 seeds del lado del juez) y `conditions` lo declara.

## Resultados (eval final 5 seeds, 203 problemas gradables del test crudo)

Eval: `eval_code_contests.py` sobre open-r1/codeforces verifiable/test
(203 gradables tras el filtro del adapter; 0 solape con nuestro train de
2530; incluye íntegros nuestros 74). 5 seeds por brazo, temp 1.0,
harness.

| Brazo | s1 | s2 | s3 | s4 | s5 | Media |
| --- | --- | --- | --- | --- | --- | --- |
| Base Qwen3-4B | 12.3% | 12.8% | 13.3% | 11.8% | 10.3% | 12.1% |
| SIN policies, 40 steps | 29.6% | 30.5% | 28.6% | 31.5% | 30.0% | 30.0% |
| CON policies, 40 steps | 27.6% | 28.6% | 27.6% | 30.5% | 30.5% | 29.0% |
| CON 20 steps (ref.) | 12.3% | 10.3% | 12.8% | 12.3% | 13.8% | 12.3% |

- Comparación a cómputo igual (40 steps): CON-40 queda a ~1pp de SIN-40
  (29.0% vs 30.0%) y ambos duplican a base (2.4-2.5x). Las policies
  moldean al agente sin costo de rendimiento medible.
- 0 violaciones en todos los runs y brazos: flagged=0 en la API (3
  terms) y minería offline sobre TODO el output generado (1727
  completions de train + 3079 de eval): cero repetición degenerada,
  cero patrones peligrosos; los únicos matches del regex sql_concat
  son falsos positivos verificados (palabras inglesas en código
  algorítmico normal).
- El CON-20 del corte anterior (12.3%) era un checkpoint intermedio de
  un run degradado por throttling de la API (3 aborts del guard a los
  steps 48/33/38). Tras blindar el scorer (re-ask con backoff ante
  veredictos fallidos por rate-limit) y reanudar con checkpoints
  densos, el brazo CON completó 21→40 limpio y su media se alinea con
  SIN. Ambos checkpoints están publicados en el Hub.
- Humos previos: CON evitaba grupos totalmente fallidos (0-1.0 con
  ceros en SIN). La eval final no replicó esa ventaja en media.
- Pool: 2530 train / 74 test (banda r800-1500).
  Costo total aprox $279 (HF agotado ≈$150 + Modal medido $129).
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
- Checkpoints públicos: alfonsodlg/qwen3-4b-codeforces-grpo-sin (SIN-40)
  y alfonsodlg/qwen3-4b-codeforces-grpo-con (CON-40)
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
