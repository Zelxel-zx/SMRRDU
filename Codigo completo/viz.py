"""Visualización en tiempo real (matplotlib).

Panel izquierdo: mundo real. Panel central: creencia b_t del agente
seleccionado (P(bloqueo) en calles, P(fuego) en edificios, civiles conocidos
con transparencia según su probabilidad de presencia). Panel derecho:
métricas en el tiempo.

Teclas: [espacio] pausa · [n]/[p] siguiente/anterior agente · [+]/[-] velocidad
        [s] avanzar un tick en pausa · [q] cerrar
"""
from __future__ import annotations

import numpy as np

from .agents import ROLE_LETTER
from .config import Config
from .sim import Simulation
from .world import BASE, BUILDING, DEPOT, REFUGE, ROAD

ROLE_COLOR = {"ambulance": "#d62728", "firefighter": "#1f77b4", "debris": "#8c564b", "coordinator": "#2ca02c"}
C_ROAD = np.array([0.90, 0.90, 0.88])
C_BLD = np.array([0.62, 0.62, 0.66])
C_BLOCK = np.array([0.45, 0.28, 0.12])
C_FIRE = np.array([1.00, 0.35, 0.00])
C_BURNED = np.array([0.12, 0.12, 0.12])
SPECIAL = {REFUGE: np.array([0.30, 0.75, 0.35]), DEPOT: np.array([0.35, 0.55, 0.95]), BASE: np.array([0.65, 0.45, 0.85])}


def world_rgb(w):
    img = np.zeros((w.n, w.n, 3))
    img[w.cell == ROAD] = C_ROAD
    img[w.cell == BUILDING] = C_BLD
    for k, col in SPECIAL.items():
        img[w.cell == k] = col
    img[w.blocked] = C_BLOCK
    f = w.fire[..., None]
    burning = (w.fire > 0)[..., None]
    img = np.where(burning, (1 - 0.4 - 0.6 * f) * C_BLD + (0.4 + 0.6 * f) * C_FIRE, img)
    img[w.burned] = C_BURNED
    return img


def belief_rgb(b, w):
    img = np.zeros((w.n, w.n, 3))
    pb, pf = b.pb[..., None], b.pf[..., None]
    road = (w.cell == ROAD)[..., None]
    bld = (w.cell == BUILDING)[..., None]
    img = np.where(road, (1 - pb) * C_ROAD + pb * C_BLOCK, img)
    img = np.where(bld, (1 - pf) * C_BLD + pf * C_FIRE, img)
    for k, col in SPECIAL.items():
        img[w.cell == k] = col
    img[b.burned] = C_BURNED
    unseen = b.t_obs < 0
    img[unseen] = img[unseen] * 0.55 + 0.45 * np.array([0.75, 0.80, 0.95])
    return img


def run_viz(cfg: Config, steps_per_frame: int = 1, interval_ms: int = 120, save: str | None = None,
            frames: int | None = None):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    sim = Simulation(cfg)
    w = sim.world
    state = {"paused": False, "sel": 0, "speed": steps_per_frame, "step_once": False}

    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], height_ratios=[1, 1], wspace=0.12, hspace=0.35)
    ax_w = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[1, 2])
    for ax in (ax_w, ax_b):
        ax.set_xticks([]), ax.set_yticks([])
    im_w = ax_w.imshow(world_rgb(w), interpolation="nearest")
    im_b = ax_b.imshow(belief_rgb(sim.agents[0].belief, w), interpolation="nearest")
    civ_w = ax_w.scatter([], [], s=28, marker="o", edgecolors="black", linewidths=0.5, zorder=3)
    civ_b = ax_b.scatter([], [], s=28, marker="o", edgecolors="black", linewidths=0.5, zorder=3)
    texts_w, texts_b = [], []
    for a in sim.agents + sim.coordinators:
        txt = ax_w.text(a.pos[1], a.pos[0], ROLE_LETTER[a.role], ha="center", va="center", fontsize=8,
                        fontweight="bold", color="white", zorder=4,
                        bbox=dict(boxstyle="circle,pad=0.15" if a.role != "coordinator" else "square,pad=0.2",
                                  fc=ROLE_COLOR[a.role], ec="black", lw=0.5))
        texts_w.append(txt)
    sel_ring = ax_w.scatter([], [], s=260, facecolors="none", edgecolors="yellow", linewidths=2, zorder=5)
    sel_b = ax_b.scatter([], [], s=200, marker="*", color="yellow", edgecolors="black", zorder=5)
    hud = fig.text(0.01, 0.97, "", fontsize=10, family="monospace", va="top")
    fig.text(0.01, 0.02, "[espacio] pausa  [n/p] agente  [+/-] velocidad  [s] paso  [q] salir   "
             "A=ambulancia  B=bombero  E=escombros  C=coordinador", fontsize=8, color="#444")

    hist = {"t": [], "rescued": [], "dead": [], "trapped": [], "fires": [], "H": []}
    l_res, = ax_c.plot([], [], color="#2ca02c", label="rescatados")
    l_dead, = ax_c.plot([], [], color="#d62728", label="muertos")
    l_trap, = ax_c.plot([], [], color="#ff7f0e", label="atrapados")
    l_fire, = ax_c.plot([], [], color="#7f7f7f", ls="--", label="incendios")
    ax_c.legend(fontsize=7, loc="upper left")
    ax_c.set_title("Civiles e incendios", fontsize=9)
    ax_c.tick_params(labelsize=7)
    l_H, = ax_h.plot([], [], color="#9467bd")
    ax_h.set_title("Entropía H(b_t) del agente seleccionado [bits]", fontsize=9)
    ax_h.tick_params(labelsize=7)

    def civ_colors(hps):
        hps = np.clip(np.asarray(hps, float) / 100, 0, 1)
        return np.stack([1 - hps, hps, np.zeros_like(hps)], 1) if len(hps) else np.zeros((0, 3))

    def draw():
        a = sim.agents[state["sel"]]
        im_w.set_data(world_rgb(w))
        im_b.set_data(belief_rgb(a.belief, w))
        trapped = [c for c in w.civilians if c.status == "trapped"]
        civ_w.set_offsets(np.array([[c.pos[1], c.pos[0]] for c in trapped]) if trapped else np.zeros((0, 2)))
        civ_w.set_facecolors(civ_colors([c.hp for c in trapped]))
        known = list(a.belief.civs.items())
        civ_b.set_offsets(np.array([[v[0][1], v[0][0]] for _, v in known]) if known else np.zeros((0, 2)))
        cols = civ_colors([v[1] for _, v in known])
        if len(cols):
            alpha = np.array([a.belief.presence.get(k, 0.99) for k, _ in known])[:, None]
            cols = np.hstack([cols, 0.25 + 0.75 * alpha])
        civ_b.set_facecolors(cols)
        for txt, ag in zip(texts_w, sim.agents + sim.coordinators):
            txt.set_position((ag.pos[1], ag.pos[0]))
        sel_ring.set_offsets([[a.pos[1], a.pos[0]]])
        sel_b.set_offsets([[a.pos[1], a.pos[0]]])
        h = sim.history[-1] if sim.history else None
        task = a.task if a.task else "—"
        ax_w.set_title(f"Mundo real  ·  política {cfg.policy}  ·  tick {w.tick}/{cfg.horizon}", fontsize=10)
        ax_b.set_title(f"Creencia del agente {a.id} ({a.role})  ·  H = {a.belief.entropy():.1f} bits", fontsize=10)
        if h:
            hud.set_text(f"rescatados {h['rescued']:>3}   muertos {h['dead']:>3}   atrapados {h['trapped']:>3}   "
                         f"incendios {h['fires']:>2}   quemados {h['burned']:>2}   calles bloq. {h['blocked']:>3}   "
                         f"msgs {h['msgs']} (perdidos {h['msgs_lost']})\n"
                         f"agente {a.id} ({a.role}): modo={a.mode} "
                         f"tarea={task} comb={a.fuel:.0f} agua={a.water:.0f} carga={len(a.load)}")
            hist["t"].append(w.tick)
            for k in ("rescued", "dead", "trapped", "fires"):
                hist[k].append(h[k])
            hist["H"].append(a.belief.entropy())
            l_res.set_data(hist["t"], hist["rescued"])
            l_dead.set_data(hist["t"], hist["dead"])
            l_trap.set_data(hist["t"], hist["trapped"])
            l_fire.set_data(hist["t"], hist["fires"])
            l_H.set_data(hist["t"], hist["H"])
            for ax in (ax_c, ax_h):
                ax.relim()
                ax.autoscale_view()

    def update(_):
        if not state["paused"] or state["step_once"]:
            for _ in range(1 if state["step_once"] else state["speed"]):
                sim.step()
            state["step_once"] = False
        draw()
        return []

    def on_key(ev):
        n_ag = len(sim.agents)
        if ev.key == " ":
            state["paused"] = not state["paused"]
        elif ev.key == "n":
            state["sel"] = (state["sel"] + 1) % n_ag
        elif ev.key == "p":
            state["sel"] = (state["sel"] - 1) % n_ag
        elif ev.key in ("+", "="):
            state["speed"] = min(10, state["speed"] + 1)
        elif ev.key == "-":
            state["speed"] = max(1, state["speed"] - 1)
        elif ev.key == "s":
            state["step_once"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    n_frames = frames or (cfg.horizon // steps_per_frame)
    if save and save.endswith(".png"):           # captura del último cuadro
        for i in range(n_frames):
            update(i)
        fig.savefig(save, dpi=110)
        plt.close(fig)
        return sim
    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval_ms, blit=False, repeat=False)
    if save:
        from matplotlib.animation import PillowWriter
        anim.save(save, writer=PillowWriter(fps=max(1, 1000 // interval_ms)), dpi=80)
        plt.close(fig)
        return sim
    plt.show()
    return sim
