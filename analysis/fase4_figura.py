"""Figura de sensibilidad para el informe (Fase IV) a partir de results/summary.csv.

Uso: python analysis/fase4_figura.py [results/summary.csv] [salida.png]
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

here = os.path.dirname(__file__)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results", "summary.csv")
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "out", "sensibilidad.png")
S = {(r["experiment"], r["condition"]): r for r in csv.DictReader(open(src, encoding="utf-8"))}


def get(exp, cond, m="survival_rate"):
    r = S[(exp, cond)]
    return float(r[m]), float(r[m + "_ci95"])


plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.1), dpi=300, sharey=True)
col = {"S1": "#9e9e9e", "S2": "#4c72b0", "S3": "#dd8452"}
panels = [("E2", "γ", ["0.5", "0.9", "0.99"], ["S2", "S3"], "(a) Factor de descuento γ"),
          ("E3", "p_fn", ["0.0", "0.2", "0.4"], ["S1", "S3"], "(b) Ruido sensorial p_fn"),
          ("E4", "p_loss", ["0.0", "0.25", "0.5"], ["S1", "S3"], "(c) Pérdida de mensajes p_loss")]
s2 = get("E1", "S2")[0]
for ax, (exp, par, vals, pols, title) in zip(axes, panels):
    for p in pols:
        ys = [get(exp, f"{p} {par}={v}") for v in vals]
        ax.errorbar(vals, [y[0] for y in ys], yerr=[y[1] for y in ys], marker="o", ms=3, capsize=2,
                    color=col[p], label=p, lw=1.2)
    if "S2" not in pols:
        ax.axhline(s2, color=col["S2"], ls="--", lw=0.9, label="S2 (oráculo)")
    ax.set_title(title, fontsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="lower left")
axes[0].set_ylabel("Supervivencia")
fig.tight_layout()
os.makedirs(os.path.dirname(dst), exist_ok=True)
fig.savefig(dst)
print("ok", dst)
