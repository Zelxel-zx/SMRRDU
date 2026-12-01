"""
Fase I - SMRRDU: Matriz de Vester, matriz de priorización ponderada,
análisis de sensibilidad de pesos y matriz de decisión de alternativas.

Uso:  python fase1_priorizacion.py [carpeta_salida]
Genera: resultados_fase1.json, vester.png
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. Variables
# ---------------------------------------------------------------------------
VARS = [
    ("E1", "Bloqueo dinámico de calles por réplicas"),
    ("E2", "Propagación estocástica del fuego"),
    ("E3", "Visibilidad reducida / ruido sensorial"),
    ("E4", "Deterioro de la salud de civiles"),
    ("E5", "Densidad y distribución de civiles atrapados"),
    ("E6", "Fiabilidad del canal de comunicación"),
    ("I1", "Capacidad de transporte"),
    ("I2", "Tiempo de respuesta"),
    ("I3", "Combustible / agua disponible"),
    ("I4", "Conocimiento parcial del mapa (entropía de la creencia)"),
    ("I5", "Factor de descuento γ (horizonte)"),
    ("I6", "Tamaño y composición de la flota"),
]
IDS = [v[0] for v in VARS]
n = len(VARS)

# ---------------------------------------------------------------------------
# 2. Matriz de Vester: influencia de la fila sobre la columna
#    0 = nula, 1 = débil, 2 = media, 3 = fuerte (juicio experto del equipo)
# ---------------------------------------------------------------------------
#          E1 E2 E3 E4 E5 E6 I1 I2 I3 I4 I5 I6
V = np.array([
    [0, 1, 1, 2, 3, 1, 0, 3, 1, 3, 0, 0],  # E1 réplicas
    [1, 0, 2, 3, 1, 0, 0, 2, 3, 2, 0, 0],  # E2 fuego
    [0, 0, 0, 0, 0, 0, 0, 2, 0, 3, 0, 0],  # E3 visibilidad
    [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],  # E4 deterioro salud
    [0, 0, 0, 1, 0, 0, 3, 2, 0, 1, 0, 2],  # E5 densidad civiles
    [0, 0, 0, 0, 0, 0, 0, 2, 0, 3, 0, 0],  # E6 comunicación
    [0, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 0],  # I1 capacidad
    [0, 2, 0, 3, 1, 0, 0, 0, 1, 0, 0, 0],  # I2 tiempo respuesta
    [0, 2, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0],  # I3 combustible/agua
    [0, 1, 0, 1, 1, 1, 0, 3, 1, 0, 0, 0],  # I4 entropía mapa
    [0, 0, 0, 1, 0, 0, 0, 2, 1, 1, 0, 0],  # I5 gamma
    [0, 2, 0, 2, 1, 1, 2, 3, 1, 2, 0, 0],  # I6 flota
])
assert V.shape == (n, n) and np.all(np.diag(V) == 0)

active = V.sum(axis=1)    # motricidad (influencia)
passive = V.sum(axis=0)   # dependencia
a_thr, p_thr = active.mean(), passive.mean()


def quadrant(a, p):
    if a >= a_thr and p >= p_thr:
        return "Crítica"
    if a >= a_thr:
        return "Activa"
    if p >= p_thr:
        return "Pasiva"
    return "Indiferente"


quad = [quadrant(a, p) for a, p in zip(active, passive)]

# ---------------------------------------------------------------------------
# 3. Matriz de priorización ponderada (escala 1-5)
#    C1 impacto en supervivencia de civiles
#    C2 grado de participación (motricidad Vester reescalada a 1-5)
#    C3 estocasticidad / variabilidad
#    C4 controlabilidad desde el diseño del agente
# ---------------------------------------------------------------------------
C1 = np.array([5, 5, 3, 5, 4, 3, 4, 5, 3, 4, 3, 4])
C3 = np.array([5, 4, 4, 3, 3, 3, 1, 2, 2, 4, 1, 1])
C4 = np.array([1, 2, 1, 1, 1, 2, 5, 3, 4, 4, 5, 5])
C2 = 1 + 4 * (active - active.min()) / (active.max() - active.min())
CRIT = np.vstack([C1, C2, C3, C4]).T  # n x 4
W = np.array([0.40, 0.25, 0.20, 0.15])
score = CRIT @ W
rank = (-score).argsort().argsort() + 1  # 1 = mayor prioridad

# ---------------------------------------------------------------------------
# 4. Sensibilidad: (a) ±0.10 en cada peso renormalizando;
#                  (b) Monte Carlo con pesos ~ Dirichlet(100·W)
# ---------------------------------------------------------------------------
TOPK = 5
base_top = set(np.argsort(-score)[:TOPK])
oat = []
for j in range(4):
    for d in (-0.10, 0.10):
        w = W.copy()
        w[j] = max(w[j] + d, 0.01)
        w = w / w.sum()
        s = CRIT @ w
        top = set(np.argsort(-s)[:TOPK])
        oat.append({"criterio": f"C{j+1}", "delta": d,
                    "top5_igual": top == base_top,
                    "top5": [IDS[i] for i in np.argsort(-s)[:TOPK]]})

N_MC = 10000
in_top = np.zeros(n)
rank_sum = np.zeros(n)
for _ in range(N_MC):
    w = RNG.dirichlet(100 * W)
    s = CRIT @ w
    order = np.argsort(-s)
    in_top[order[:TOPK]] += 1
    rank_sum += (-s).argsort().argsort() + 1
p_top = in_top / N_MC
mean_rank = rank_sum / N_MC

# ---------------------------------------------------------------------------
# 5. Matriz de decisión de alternativas (escala 1-5)
# ---------------------------------------------------------------------------
ALT = ["S1 Reactiva pura", "S2 MDP centralizado (obs. total)",
       "S3 Híbrida POMDP/Dec-POMDP aprox. + comunicación"]
ACRIT = [  # (nombre, peso, [S1, S2, S3])
    ("Calidad de decisión / optimalidad", 0.25, [1, 4, 4]),
    ("Robustez ante incertidumbre y observabilidad parcial", 0.25, [3, 1, 5]),
    ("Complejidad computacional / latencia", 0.15, [5, 2, 3]),
    ("Escalabilidad con el número de agentes", 0.15, [5, 1, 4]),
    ("Tolerancia a fallos (descentralización)", 0.10, [4, 1, 4]),
    ("Alineación con el enunciado (híbrida + VI/PI)", 0.10, [1, 3, 5]),
]
aw = np.array([c[1] for c in ACRIT])
am = np.array([c[2] for c in ACRIT])  # crit x alt
assert abs(aw.sum() - 1) < 1e-9
alt_score = aw @ am

alt_mc = np.zeros(3)
for _ in range(N_MC):
    w = RNG.dirichlet(100 * aw)
    alt_mc[np.argmax(w @ am)] += 1

# ---------------------------------------------------------------------------
# 6. Salidas
# ---------------------------------------------------------------------------
res = {
    "variables": [
        {"id": IDS[i], "nombre": VARS[i][1], "activa": int(active[i]),
         "pasiva": int(passive[i]), "cuadrante": quad[i],
         "C1": int(C1[i]), "C2": round(float(C2[i]), 2), "C3": int(C3[i]),
         "C4": int(C4[i]), "puntaje": round(float(score[i]), 3),
         "rank": int(rank[i]), "p_top5": round(float(p_top[i]), 3),
         "rank_medio": round(float(mean_rank[i]), 2)}
        for i in range(n)],
    "umbral_activa": round(float(a_thr), 2),
    "umbral_pasiva": round(float(p_thr), 2),
    "pesos": W.tolist(),
    "sensibilidad_oat": oat,
    "oat_top5_estable": sum(o["top5_igual"] for o in oat),
    "vester": V.tolist(),
    "alternativas": {
        "nombres": ALT,
        "criterios": [{"nombre": c[0], "peso": c[1], "puntajes": c[2]} for c in ACRIT],
        "puntaje": [round(float(x), 2) for x in alt_score],
        "p_ganadora_mc": [round(float(x) / N_MC, 3) for x in alt_mc],
    },
}
(OUT / "resultados_fase1.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

# Gráfico de Vester
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {"Crítica": "#c0392b", "Activa": "#e67e22", "Pasiva": "#2980b9", "Indiferente": "#7f8c8d"}
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
labels = {}
for i in range(n):
    ax.scatter(passive[i], active[i], s=22, color=colors[quad[i]], zorder=3,
               edgecolor="white", linewidth=0.8)
    labels.setdefault((passive[i], active[i]), []).append(IDS[i])
for (x, y), ids in labels.items():  # puntos coincidentes comparten etiqueta
    ax.annotate(", ".join(ids), (x, y), textcoords="offset points",
                xytext=(3, 2), fontsize=6.5)
ax.axvline(p_thr, color="black", lw=0.8, ls="--")
ax.axhline(a_thr, color="black", lw=0.8, ls="--")
xmax, ymax = passive.max() + 2, active.max() + 2
ax.set_xlim(0, xmax); ax.set_ylim(0, ymax)
kw = dict(fontsize=6, style="italic", alpha=0.75)
ax.text(xmax - 0.3, ymax - 0.6, "CRÍTICAS", ha="right", **kw)
ax.text(0.3, ymax - 0.6, "ACTIVAS", ha="left", **kw)
ax.text(xmax - 0.3, 0.4, "PASIVAS", ha="right", **kw)
ax.text(0.3, 0.4, "INDIFERENTES", ha="left", **kw)
ax.set_xlabel("Dependencia (suma pasiva)")
ax.set_ylabel("Motricidad (suma activa)")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "vester.png")
print(json.dumps({k: res[k] for k in ("umbral_activa", "umbral_pasiva", "oat_top5_estable")}, indent=1))
for v in sorted(res["variables"], key=lambda r: r["rank"]):
    print(v["rank"], v["id"], v["cuadrante"], v["activa"], v["pasiva"], v["puntaje"], v["p_top5"], v["rank_medio"])
print(res["alternativas"]["puntaje"], res["alternativas"]["p_ganadora_mc"])
