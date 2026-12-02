"""Experimentos de la Fase IV: múltiples episodios por condición.

    python scripts/run_experiments.py                 # todo, 30 episodios por condición
    python scripts/run_experiments.py --quick         # prueba rápida (5 episodios)
    python scripts/run_experiments.py --only E1,E2 --episodes 50 --workers 8

Experimentos
    E1  políticas S1 (reactiva), S2 (MDP centralizado, oráculo) y S3 (híbrida POMDP)
    E2  sensibilidad a γ ∈ {0,5; 0,9; 0,99} (S2 y S3)
    E3  sensibilidad al ruido sensorial p_fn ∈ {0; 0,2; 0,4} (S1 y S3)
    E4  sensibilidad a la pérdida de mensajes p_loss ∈ {0; 0,25; 0,5} (S1 y S3)
    E5  Value Iteration vs. Policy Iteration (S3)

Todas las condiciones usan las mismas semillas (números aleatorios comunes),
por lo que las comparaciones entre políticas son pareadas.

Salidas en results/: episodes.csv, summary.csv, tests.csv, figuras *.png,
logs/ (series por tick) y run_log.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from smrrdu.config import Config  # noqa: E402
from smrrdu.sim import Simulation  # noqa: E402

METRICS = ["survival_rate", "mean_response", "burned_pct", "route_avail", "resources_per_rescue",
           "mean_entropy", "msgs_sent", "ms_per_tick", "utility"]
LABELS = {"survival_rate": "Supervivencia", "mean_response": "Tiempo de respuesta [ticks]",
          "burned_pct": "Edificios quemados [%]", "route_avail": "Disponibilidad de rutas",
          "resources_per_rescue": "Recursos por rescate", "mean_entropy": "Entropía media H(b_t) [bits]",
          "msgs_sent": "Mensajes enviados", "ms_per_tick": "Cómputo por tick [ms]",
          "utility": "Utilidad acumulada del episodio"}


def experiments(n_ep: int):
    seeds = list(range(n_ep))
    E = {}
    E["E1"] = [("E1", f"{p}", {"policy": p}) for p in ("S1", "S2", "S3")]
    E["E2"] = [("E2", f"{p} γ={g}", {"policy": p, "gamma": g}) for p in ("S2", "S3") for g in (0.5, 0.9, 0.99)]
    E["E3"] = [("E3", f"{p} p_fn={v}", {"policy": p, "p_fn": v}) for p in ("S1", "S3") for v in (0.0, 0.2, 0.4)]
    E["E4"] = [("E4", f"{p} p_loss={v}", {"policy": p, "p_loss": v}) for p in ("S1", "S3") for v in (0.0, 0.25, 0.5)]
    E["E5"] = [("E5", f"S3 {m.upper()}", {"policy": "S3", "planner": m}) for m in ("vi", "pi")]
    return E, seeds


def run_one(job):
    exp, label, overrides, seed, keep_log = job
    cfg = Config(seed=seed, log_msgs=bool(keep_log)).with_(**overrides)
    sim = Simulation(cfg)
    t0 = time.perf_counter()
    s = sim.run()
    s.update({"experiment": exp, "condition": label, "wall_s": time.perf_counter() - t0})
    if not keep_log:
        return s, None, None
    msgs = [{**m, "sender_role": sim.role_of(m["sender"]), "receiver_role": sim.role_of(m["receiver"])}
            for m in sim.bus.log]
    return s, sim.history, msgs


def ci95(x):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) < 2:
        return float(np.mean(x)) if len(x) else float("nan"), float("nan"), float("nan")
    m, sd = x.mean(), x.std(ddof=1)
    try:
        from scipy import stats
        t = stats.t.ppf(0.975, len(x) - 1)
    except ImportError:
        t = 1.96
    return float(m), float(sd), float(t * sd / math.sqrt(len(x)))


def paired_test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    try:
        from scipy import stats
        t = stats.ttest_rel(a, b)
        try:
            wil = stats.wilcoxon(a, b).pvalue
        except ValueError:
            wil = float("nan")
        return float(t.statistic), float(t.pvalue), float(wil)
    except ImportError:
        d = a - b
        tstat = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-12)
        return float(tstat), float("nan"), float("nan")


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def plots(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = defaultdict(list)
    for r in rows:
        by[(r["experiment"], r["condition"])].append(r)

    # E1: barras con IC 95 %
    if any(k[0] == "E1" for k in by):
        conds = ["S1", "S2", "S3"]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
        for ax, m in zip(axes, ["survival_rate", "mean_response", "burned_pct", "resources_per_rescue"]):
            stats_ = [ci95([r[m] for r in by[("E1", c)]]) for c in conds]
            ax.bar(conds, [s[0] for s in stats_], yerr=[s[2] for s in stats_], capsize=4,
                   color=["#9e9e9e", "#4c72b0", "#dd8452"])
            ax.set_title(LABELS[m], fontsize=9)
            ax.tick_params(labelsize=8)
        fig.suptitle("E1. Comparación de políticas (media ± IC 95 %)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "E1_politicas.png"), dpi=150)
        plt.close(fig)

    def sweep(exp, param, values, pols, metrics, fname, title):
        if not any(k[0] == exp for k in by):
            return
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.2))
        for ax, m in zip(np.atleast_1d(axes), metrics):
            for p in pols:
                ys = [ci95([r[m] for r in by[(exp, f"{p} {param}={v}")]]) for v in values]
                ax.errorbar([str(v) for v in values], [y[0] for y in ys], yerr=[y[2] for y in ys],
                            marker="o", capsize=3, label=p)
            ax.set_title(LABELS[m], fontsize=9)
            ax.set_xlabel(param)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=8)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=150)
        plt.close(fig)

    sweep("E2", "γ", [0.5, 0.9, 0.99], ["S2", "S3"], ["survival_rate", "mean_response", "ms_per_tick"],
          "E2_gamma.png", "E2. Sensibilidad al factor de descuento γ")
    sweep("E3", "p_fn", [0.0, 0.2, 0.4], ["S1", "S3"], ["survival_rate", "mean_response", "mean_entropy"],
          "E3_ruido.png", "E3. Sensibilidad al ruido sensorial")
    sweep("E4", "p_loss", [0.0, 0.25, 0.5], ["S1", "S3"], ["survival_rate", "mean_response", "msgs_sent"],
          "E4_perdida.png", "E4. Sensibilidad a la pérdida de mensajes")


def main():
    ap = argparse.ArgumentParser(description="SMRRDU – experimentos")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--only", default="E1,E2,E3,E4,E5")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--quick", action="store_true", help="5 episodios por condición")
    args = ap.parse_args()
    n_ep = 5 if args.quick else args.episodes
    out = os.path.abspath(args.out)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)

    E, seeds = experiments(n_ep)
    wanted = [e.strip() for e in args.only.split(",")]
    jobs = []
    for e in wanted:
        for exp, label, ov in E[e]:
            for s in seeds:
                jobs.append((exp, label, ov, s, exp == "E1" and s == 0))
    t0 = time.time()
    print(f"{len(jobs)} episodios · {args.workers} procesos · salida: {out}")
    rows, done = [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for s, hist, msgs in ex.map(run_one, jobs, chunksize=2):
            rows.append(s)
            done += 1
            if hist:
                write_csv(os.path.join(out, "logs", f"E1_{s['policy']}_seed{s['seed']}_ticks.csv"), hist)
            if msgs:
                write_csv(os.path.join(out, "logs", f"E1_{s['policy']}_seed{s['seed']}_mensajes.csv"), msgs,
                          ["tick", "performative", "sender", "sender_role", "receiver", "receiver_role",
                           "content", "delivered"])
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f} s)")

    write_csv(os.path.join(out, "episodes.csv"), rows)

    # resumen por condición
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["condition"])].append(r)
    summary = []
    for (exp, cond), rs in groups.items():
        row = {"experiment": exp, "condition": cond, "n": len(rs)}
        for m in METRICS:
            mean, sd, half = ci95([r[m] for r in rs])
            row[m] = round(mean, 4)
            row[m + "_sd"] = round(sd, 4)
            row[m + "_ci95"] = round(half, 4)
        summary.append(row)
    write_csv(os.path.join(out, "summary.csv"), summary)

    # pruebas pareadas (mismas semillas)
    tests = []

    def add_test(exp, a, b, metric="survival_rate"):
        A = {r["seed"]: r[metric] for r in groups.get((exp, a), [])}
        B = {r["seed"]: r[metric] for r in groups.get((exp, b), [])}
        common = sorted(set(A) & set(B))
        if len(common) >= 3:
            t, p, w = paired_test([A[s] for s in common], [B[s] for s in common])
            tests.append({"experiment": exp, "comparison": f"{a} vs {b}", "metric": metric, "n": len(common),
                          "mean_diff": round(float(np.mean([A[s] - B[s] for s in common])), 4),
                          "t": round(t, 3), "p_ttest": p, "p_wilcoxon": w})

    for m in ("survival_rate", "mean_response", "burned_pct"):
        add_test("E1", "S3", "S1", m)
        add_test("E1", "S2", "S3", m)
    for p in ("S2", "S3"):
        add_test("E2", f"{p} γ=0.99", f"{p} γ=0.9")
        add_test("E2", f"{p} γ=0.99", f"{p} γ=0.9", "ms_per_tick")
    for v in (0.0, 0.2, 0.4):
        add_test("E3", f"S3 p_fn={v}", f"S1 p_fn={v}")
    for v in (0.0, 0.25, 0.5):
        add_test("E4", f"S3 p_loss={v}", f"S1 p_loss={v}")
    add_test("E5", "S3 PI", "S3 VI")
    write_csv(os.path.join(out, "tests.csv"), tests)

    plots(out, rows)
    with open(os.path.join(out, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write(f"experimentos: {wanted} · episodios por condición: {n_ep} · semillas: {seeds}\n")
        fh.write(f"duración total: {time.time() - t0:.1f} s\n")
        fh.write("configuración base:\n" + json.dumps(Config().to_dict(), indent=2, ensure_ascii=False) + "\n")

    # tabla en consola
    print("\nResumen (media ± IC 95 %):")
    print(f"{'exp':<4} {'condición':<16} {'superv.':>14} {'respuesta':>14} {'quemados %':>14} {'ms/tick':>9}")
    for r in summary:
        print(f"{r['experiment']:<4} {r['condition']:<16} "
              f"{r['survival_rate']:>7.3f}±{r['survival_rate_ci95']:<6.3f} "
              f"{r['mean_response']:>7.1f}±{r['mean_response_ci95']:<6.1f} "
              f"{r['burned_pct']:>7.1f}±{r['burned_pct_ci95']:<6.1f} {r['ms_per_tick']:>8.1f}")
    if tests:
        print("\nPruebas pareadas:")
        for t in tests:
            print(f"  {t['experiment']} {t['comparison']:<26} {t['metric']:<15} Δ={t['mean_diff']:+.4f}  "
                  f"p(t)={t['p_ttest']:.4g}  p(Wilcoxon)={t['p_wilcoxon']:.4g}")
    print(f"\nListo en {time.time() - t0:.0f} s. Resultados en {out}")


if __name__ == "__main__":
    main()
