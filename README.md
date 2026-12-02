# SMRRDU — Sistema Multiagente de Rescate y Respuesta ante Desastres Urbanos

Trabajo final de **Topics in Computer Science** (alternativa 2, inspirada en RoboCup Rescue).
Tras un sismo, brigadas autónomas heterogéneas (ambulancias, bomberos y unidades de remoción de
escombros, coordinadas por agentes de sector) deben despejar vías, apagar incendios y rescatar
civiles mientras ocurren réplicas impredecibles, con sensores ruidosos y comunicación con pérdidas.

El simulador compara tres arquitecturas:

| Política | Descripción |
|---|---|
| **S1** – reactiva pura | Reglas por prioridad + búsqueda en anchura; la última observación se toma como verdad; difunde lo que ve a todos. |
| **S2** – MDP centralizado | Un planificador central conoce el estado real (oráculo), asigna tareas con el método húngaro y cada agente sigue una política de Value/Policy Iteration. Sirve como **cota superior**. |
| **S3** – híbrida por capas (propuesta) | Capa reactiva (veta movimientos inseguros) + capa deliberativa (creencia bayesiana b_t + Value/Policy Iteration, aproximación QMDP) + capa cooperativa (coordinadores de sector que fusionan observaciones y asignan tareas con FIPA Contract-Net). |

## Instalación

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
```

## Uso

**Demostración 3D en vivo (recomendada para la sustentación)**

```bash
python scripts/run_demo3d.py                          # S3, parámetros por defecto
python scripts/run_demo3d.py --policy S1              # política reactiva, misma semilla
python scripts/run_demo3d.py --p-fn 0.4 --p-loss 0.5  # más ruido y más mensajes perdidos
```

![Demo 3D](docs/demo3d.png)

Ciudad en 3D con edificios, incendios, colapsos y calles bloqueadas; civiles atrapados como marcadores
de verde (sano) a rojo (crítico); ambulancias, bomberos, unidades de escombros y torres de los
coordinadores. Los mensajes FIPA-ACL viajan como rayos entre agentes (amarillo CFP, celeste PROPOSE,
verde ACCEPT, rojo REJECT/REFUSE) y los que se pierden se cortan con una X roja. La consola de la
derecha registra cada ronda de Contract-Net. Con **V** se cambia a la vista de **creencia** del agente
seleccionado: lo que nunca ha observado queda bajo una niebla azul.

![Vista de creencia](docs/demo3d_creencia.png)

| Tecla | Acción |
|---|---|
| Arrastrar ratón / flechas | Girar la cámara |
| Rueda | Zoom |
| Espacio · S | Pausa · avanzar un tick en pausa |
| + / − | Velocidad de la simulación |
| N / P | Agente siguiente / anterior |
| V | Realidad ↔ creencia del agente seleccionado |
| K · I · L · F | Radio del sensor · mostrar también INFORM · leyenda · seguir al agente |
| 1 / 2 / 3 | Reiniciar con S1 / S2 / S3 (misma semilla, para comparar) |
| R · Esc | Reiniciar · salir |


**Demostración 2D** (matplotlib: mundo real, creencia del agente seleccionado y métricas):

```bash
python scripts/run_demo.py                          # S3, parámetros por defecto
python scripts/run_demo.py --policy S1 --seed 3     # política reactiva
python scripts/run_demo.py --p-fn 0.4 --p-loss 0.5  # más ruido y pérdida de mensajes
python scripts/run_demo.py --gamma 0.99 --planner pi
python scripts/run_demo.py --config configs/alto_ruido.json
python scripts/run_demo.py --save demo.gif --frames 150   # exportar sin abrir ventana
python scripts/run_demo.py --log-msgs mensajes.csv        # guardar la traza FIPA-ACL del episodio
```

Con `--log-msgs` se guarda cada mensaje (tick, performativa, emisor y receptor con su rol, contenido
resumido y si llegó o se perdió). Al terminar, el resumen incluye la utilidad acumulada del episodio
(`utility`, Σ r_t) y la descontada (`disc_utility`, Σ γ^t r_t).

Teclas: `espacio` pausa · `n`/`p` cambiar de agente · `+`/`-` velocidad · `s` avanzar un tick · `q` salir.
Letras en el mapa: **A** ambulancia, **B** bombero, **E** escombros, **C** coordinador de sector.

**Experimentos** (múltiples episodios con semillas comunes):

```bash
python scripts/run_experiments.py --quick                 # prueba rápida, 5 episodios por condición
python scripts/run_experiments.py --episodes 30           # corrida completa
python scripts/run_experiments.py --only E1,E2 --workers 8
```

| Exp. | Qué compara |
|---|---|
| E1 | S1 vs. S2 vs. S3 |
| E2 | γ ∈ {0,5; 0,9; 0,99} para S2 y S3 |
| E3 | ruido sensorial p_fn ∈ {0; 0,2; 0,4} para S1 y S3 |
| E4 | pérdida de mensajes p_loss ∈ {0; 0,25; 0,5} para S1 y S3 |
| E5 | Value Iteration vs. Policy Iteration (S3) |

Salidas en `results/`: `episodes.csv` (una fila por episodio), `summary.csv` (media, desviación e
IC 95 % por condición), `tests.csv` (pruebas t pareadas y de Wilcoxon), figuras `E*.png`,
`logs/` (series por tick y, para la semilla 0 de E1, la traza de mensajes `*_mensajes.csv`) y `run_log.txt`.

Cada episodio registra además la utilidad acumulada (`utility`, Σ r_t) y la descontada
(`disc_utility`, Σ γ^t r_t). La recompensa del equipo sigue la función R del modelo: rescate
4 + 4(1 − hp/100), incendio apagado 4, escombro despejado 2,5 y −0,02 por movimiento;
`episodes.csv` incluye el desglose por componente (`utility_rescue`, `utility_fire`,
`utility_clear`, `utility_moves`).

Evidencias adicionales: `python analysis/dd_evidencias.py` (convergencia de VI/PI y curvas por
episodio) y `python analysis/dd_traza_contractnet.py` (una ronda de Contract-Net).

**Pruebas**: `python -m pytest -q`

## Estructura

```
smrrdu/
  config.py     parámetros (variables E1–E6 e I1–I6 del análisis)
  world.py      entorno estocástico: grilla urbana, réplicas, fuego, civiles, sensores ruidosos
  belief.py     creencia factorizada b_t, actualización bayesiana y entropía H(b_t)
  planning.py   MDP de navegación; Value Iteration y Policy Iteration; BFS
  comms.py      mensajes FIPA-ACL (inform, cfp, propose, accept-proposal…) con pérdida
  agents.py     roles, capas reactiva/deliberativa/cooperativa, Contract-Net, asignación húngara
  sim.py        bucle de simulación y métricas
  viz.py        visualización 2D en tiempo real (matplotlib)
  viz3d.py      demostración 3D en tiempo real (PyGame)
scripts/        run_demo3d.py, run_demo.py, run_experiments.py
configs/        configuraciones JSON de ejemplo
tests/          pruebas del núcleo
analysis/       priorización de variables de la Fase I (matriz de Vester)
docs/           informe técnico (Informe_SMRRDU.docx), capturas y script que lo genera
```

## Modelo (resumen)

* **Entorno**: grilla de 20 × 20 con calles cada 3 celdas; refugio, depósitos y bases. Réplicas con
  probabilidad `p_r` por tick que bloquean calles y atrapan civiles; fuego como autómata celular con
  probabilidad `p_f`; los edificios consumidos colapsan y bloquean calles; la salud de los civiles
  decae `delta` por tick (el triple si su edificio arde).
* **POMDP por agente** ⟨S, A, Z, T, O, R, γ⟩: el estado oculto es el bloqueo de cada calle, el fuego
  de cada edificio y los civiles atrapados; la observación Z llega con falsos negativos `p_fn` y
  falsos positivos `p_fp`; la creencia se actualiza con Bayes y se mide con su entropía.
* **Decisión**: Value/Policy Iteration sobre el MDP de navegación ponderado por la creencia (QMDP);
  la recompensa ubica el valor de cada tarea en sus celdas de acceso y γ controla el horizonte.
* **Coordinación (S3)**: Contract-Net con CFP de varias tareas; cada agente oferta la utilidad
  esperada valor·γ^d; el coordinador adjudica las mejores parejas y espera confirmación del agente.
* **Números aleatorios comunes**: la dinámica de cada tick usa su propio generador, así que las tres
  políticas enfrentan las mismas réplicas con la misma semilla.

Todos los parámetros están en `smrrdu/config.py` y pueden cambiarse por línea de comandos o JSON.
