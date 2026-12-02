import sys, time, json, csv
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from smrrdu.config import Config
from smrrdu.sim import Simulation
from smrrdu import planning
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_dd") + "/"
os.makedirs(OUT + "fig", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "font.size": 10})

# ---------- 1) traza FIPA-ACL (S3, semilla 0) ----------
cfg = Config().with_(policy="S3", seed=0)
sim = Simulation(cfg)
log = []
orig = sim.bus.send
def send(m):
    ok = orig(m)
    log.append((m.tick, m.performative, m.sender, m.receiver, m.content, ok))
    return ok
sim.bus.send = send
for _ in range(40): sim.step()
role = {a.id: a.role for a in sim.agents}
for c in sim.coordinators: role[c.id] = f"coord_s{c.sector}"
name = {"ambulance": "amb", "firefighter": "bomb", "debris": "esc"}
def who(i): r = role.get(i, "?"); return f"{name.get(r, r)}_{i}" if not r.startswith("coord") else r
def short(perf, c):
    if perf == "cfp": return "tareas=" + ", ".join(f"{t[0][0]}:{t[0][1]}" if isinstance(t[0], tuple) else str(t[0]) for t in c["tasks"][:3])
    if perf == "propose": return "ofertas=" + ", ".join(f"{k[0]}:{k[1]} u={v:.2f}" for k, v in list(c["offers"].items())[:2])
    if perf in ("accept-proposal", "failure"): return f"tarea={c['task'][0]}:{c['task'][1]}"
    if perf == "inform":
        if "commit" in c: return f"commit={c['commit'][0]}:{c['commit'][1]}"
        if "done" in c: return f"done={c['done'][0]}:{c['done'][1]}"
        if "belief" in c: return "creencia fusionada del sector"
        if "obs" in c: return f"observación desde {c['pos']}"
    return ""
# pick a tick window containing a full contract net round with accept
ticks = sorted({t for t, p, *_ in log if p == "accept-proposal"})
T = ticks[0] if ticks else 10
sel = [l for l in log if l[0] == T and l[1] != "inform" or (l[0] == T and "commit" in l[4])]
# keep one coordinator's round
coord = next(l[2] for l in sel if l[1] == "accept-proposal")
rnd = [l for l in sel if coord in (l[2], l[3])][:14]
trace = [{"tick": t, "perf": p, "de": who(s), "a": who(r), "contenido": short(p, c), "entregado": "sí" if ok else "perdido"} for t, p, s, r, c, ok in rnd]
by = {}
for t, p, s, r, c, ok in log: by[p] = by.get(p, 0) + 1
lost = sum(1 for l in log if not l[5])
json.dump({"tick": T, "trace": trace, "by_type_40ticks": by, "sent": len(log), "lost": lost}, open(OUT + "trace.json", "w"), ensure_ascii=False, indent=1)
print("trace tick", T, len(trace), by, lost)

# ---------- 2) convergencia VI / PI vs gamma ----------
w = sim.world
mdp = planning.GridMDP(w.passable_static)
a0 = sim.agents[0]
R = a0.reward_grid(a0.resource_goal() if a0.resource_goal() else None)
if R.max() <= 0:
    R = np.zeros_like(R, dtype=float); R[tuple(w.shelter) if hasattr(w, "shelter") else (0, 0)] = 5
pb = a0.belief.pb
conv = []
for g in [0.5, 0.7, 0.9, 0.95, 0.99]:
    for meth in ["vi", "pi"]:
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); V, Q, it = mdp.solve(meth, pb, R, g, slip=0.05, eps=1e-3); ts.append((time.perf_counter() - t0) * 1000)
        conv.append({"gamma": g, "metodo": meth, "iter": it, "ms": float(np.median(ts))})
# residual curve VI
res = {}
for g in [0.5, 0.9, 0.99]:
    p_, R_, term = mdp._model(pb, R, 0.05)
    V = np.zeros(mdp.S); rr = []
    for k in range(5000):
        Q = mdp._q(V, p_, R_, term, g); Vn = Q.max(1); Vn[term] = 0
        d = np.abs(Vn - V).max(); V = Vn; rr.append(d)
        if d < 1e-3 * (1 - g) / g: break
    res[g] = rr
json.dump(conv, open(OUT + "conv.json", "w"), indent=1)
print(conv)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for g, rr in res.items():
    ax[0].semilogy(range(1, len(rr) + 1), rr, label=f"γ = {g}")
ax[0].set_xlabel("Iteración"); ax[0].set_ylabel("‖V$_{k+1}$ − V$_k$‖$_∞$"); ax[0].set_title("(a) Residuo de Value Iteration"); ax[0].legend(frameon=False)
gs = [0.5, 0.7, 0.9, 0.95, 0.99]
for meth, lab, mk in [("vi", "Value Iteration", "o"), ("pi", "Policy Iteration", "s")]:
    ax[1].plot(gs, [c["ms"] for c in conv if c["metodo"] == meth], marker=mk, label=lab)
ax[1].set_xlabel("γ"); ax[1].set_ylabel("ms por resolución"); ax[1].set_title("(b) Tiempo de planificación"); ax[1].legend(frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "fig/convergencia.png", dpi=200)

# ---------- 3) curvas por episodio (10 semillas x 3 políticas) ----------
N = 10
curves = {}
ent = []
for pol in ["S1", "S2", "S3"]:
    M = []
    for s in range(N):
        sm = Simulation(Config().with_(policy=pol, seed=s)); sm.run()
        h = sm.history
        M.append([r["rescued"] for r in h][:300])
        if pol == "S3": ent.append([r["entropy"] for r in h][:300])
    L = min(len(m) for m in M); curves[pol] = np.array([m[:L] for m in M])
    print(pol, curves[pol][:, -1].mean())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
col = {"S1": "#7a7a7a", "S2": "#2f5d8a", "S3": "#c0392b"}
for pol, M in curves.items():
    m, sd = M.mean(0), M.std(0); x = np.arange(1, len(m) + 1)
    ax[0].plot(x, m, color=col[pol], label=pol); ax[0].fill_between(x, m - sd, m + sd, color=col[pol], alpha=0.15, lw=0)
ax[0].set_xlabel("Tick"); ax[0].set_ylabel("Civiles rescatados (acum.)"); ax[0].set_title("(a) Rescates acumulados, media ± DE"); ax[0].legend(frameon=False)
E = np.array([e[:min(map(len, ent))] for e in ent]); m, sd = E.mean(0), E.std(0); x = np.arange(1, len(m) + 1)
ax[1].plot(x, m, color=col["S3"]); ax[1].fill_between(x, m - sd, m + sd, color=col["S3"], alpha=0.15, lw=0)
ax[1].set_xlabel("Tick"); ax[1].set_ylabel("H(b$_t$) [bits]"); ax[1].set_title("(b) Entropía de la creencia (S3)")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "fig/curvas_episodio.png", dpi=200)
json.dump({p: {"final_mean": float(M[:, -1].mean()), "final_sd": float(M[:, -1].std()), "t50": float(np.mean([np.argmax(r >= 0.5 * r[-1]) for r in M]))} for p, M in curves.items()} | {"H0": float(E[:, 0].mean()), "H50": float(E[:, 49].mean()), "Hend": float(E[:, -1].mean())}, open(OUT + "curves.json", "w"), indent=1)
print(open(OUT + "curves.json").read())
