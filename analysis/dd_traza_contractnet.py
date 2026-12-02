import sys, json
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smrrdu.config import Config
from smrrdu.sim import Simulation
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_dd"), exist_ok=True)
sim = Simulation(Config().with_(policy="S3", seed=0)); log = []; orig = sim.bus.send
def send(m):
    ok = orig(m); log.append((m.tick, m.performative, m.sender, m.receiver, m.content, ok)); return ok
sim.bus.send = send
for _ in range(120): sim.step()
role = {a.id: a.role for a in sim.agents}
for c in sim.coordinators: role[c.id] = f"coord_s{c.sector}"
nm = {"ambulance": "amb", "firefighter": "bomb", "debris": "esc"}
who = lambda i: role[i] if role[i].startswith("coord") else f"{nm[role[i]]}_{i}"
def short(p, c):
    f = lambda t: f"{t[0]}:{t[1]}"
    if p == "cfp": return "tareas=" + ", ".join(f(t[0]) for t in c["tasks"][:3])
    if p == "propose": return "ofertas=" + ", ".join(f"{f(k)} u={v:.2f}" for k, v in list(c["offers"].items())[:2])
    if p in ("accept-proposal", "failure"): return "tarea=" + f(c["task"])
    if p == "refuse": return "sin oferta"
    if p == "reject-proposal": return "oferta no adjudicada"
    if p == "inform" and "commit" in c: return "commit=" + f(c["commit"])
    return ""
best = None
for T in range(1, 120):
    for co in [c.id for c in sim.coordinators]:
        r = [l for l in log if l[0] == T and co in (l[2], l[3]) and (l[1] != "inform" or "commit" in l[4])]
        kinds = {l[1] for l in r}
        sc = len(kinds) + ("reject-proposal" in kinds) * 2 + ("refuse" in kinds)
        if 6 <= len(r) <= 14 and (best is None or sc > best[0]): best = (sc, T, r)
sc, T, r = best
tr = [{"tick": t, "perf": p, "de": who(s), "a": who(rc), "contenido": short(p, c), "entregado": "sí" if ok else "perdido"} for t, p, s, rc, c, ok in r]
json.dump({"tick": T, "trace": tr}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_dd", "trace2.json"), "w"), ensure_ascii=False, indent=1)
print(T); [print(x) for x in tr]
