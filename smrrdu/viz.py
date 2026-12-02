"""Visualización en tiempo real (matplotlib).

Panel izquierdo: mundo real. Panel central: creencia b_t del agente
seleccionado (P(bloqueo) en calles, P(fuego) en edificios, civiles conocidos
con transparencia según su probabilidad de presencia). Panel derecho:
métricas en el tiempo.

Teclas: [espacio] pausa · [n]/[p] siguiente/anterior agente · [+]/[-] velocidad
        [s] avanzar un tick en pausa · [q] cerrar
"""
from __future__ import annotations

import threading
import time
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
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.9], height_ratios=[1, 1],
                          top=0.86, bottom=0.08, left=0.03, right=0.98, wspace=0.12, hspace=0.35)

    # Eje dedicado al HUD y títulos dinámicos (garantiza a.axes != None y dibujo dentro de bbox)
    ax_hud = fig.add_axes([0.01, 0.88, 0.98, 0.11])
    ax_hud.set_axis_off()

    ax_w = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[1, 2])
    for ax in (ax_w, ax_b):
        ax.set_xticks([]), ax.set_yticks([])

    im_w = ax_w.imshow(world_rgb(w), interpolation="nearest", animated=True)
    im_b = ax_b.imshow(belief_rgb(sim.agents[0].belief, w), interpolation="nearest", animated=True)
    civ_w = ax_w.scatter([], [], s=28, marker="o", edgecolors="black", linewidths=0.5, zorder=3, animated=True)
    civ_b = ax_b.scatter([], [], s=28, marker="o", edgecolors="black", linewidths=0.5, zorder=3, animated=True)

    ag_pos = np.array([[a.pos[1], a.pos[0]] for a in sim.agents])
    ag_cols = [ROLE_COLOR[a.role] for a in sim.agents]
    agents_sc = ax_w.scatter(ag_pos[:, 0], ag_pos[:, 1], s=145, c=ag_cols,
                             edgecolors="black", linewidths=0.6, zorder=4, animated=True)
    if sim.coordinators:
        co_pos = np.array([[c.pos[1], c.pos[0]] for c in sim.coordinators])
        coords_sc = ax_w.scatter(co_pos[:, 0], co_pos[:, 1], s=155, marker="s",
                                 c=ROLE_COLOR["coordinator"], edgecolors="black",
                                 linewidths=0.6, zorder=4, animated=True)
    else:
        coords_sc = ax_w.scatter([], [], s=155, marker="s", animated=True)

    texts_w = [
        ax_w.text(a.pos[1], a.pos[0], ROLE_LETTER[a.role], ha="center", va="center",
                  fontsize=8, fontweight="bold", color="white", zorder=5, animated=True)
        for a in sim.agents + sim.coordinators
    ]

    sel_ring = ax_w.scatter([], [], s=260, facecolors="none", edgecolors="yellow", linewidths=2, zorder=6, animated=True)
    sel_b = ax_b.scatter([], [], s=200, marker="*", color="yellow", edgecolors="black", zorder=6, animated=True)

    # Textos animados alojados dentro de ax_hud
    hud = ax_hud.text(0.0, 0.95, "", fontsize=9.5, family="monospace", va="top",
                      transform=ax_hud.transAxes, animated=True)
    t_w = ax_hud.text(0.02, 0.05, "", fontsize=10, va="bottom",
                      transform=ax_hud.transAxes, animated=True)
    t_b = ax_hud.text(0.36, 0.05, "", fontsize=10, va="bottom",
                      transform=ax_hud.transAxes, animated=True)

    fig.text(0.01, 0.02, "[espacio] pausa  [n/p] agente  [+/-] velocidad  [s] paso  [q] salir   "
             "A=ambulancia  B=bombero  E=escombros  C=coordinador", fontsize=8, color="#444")

    hist = {"t": [], "rescued": [], "dead": [], "trapped": [], "fires": [], "H": []}
    l_res, = ax_c.plot([], [], color="#2ca02c", label="rescatados", animated=True)
    l_dead, = ax_c.plot([], [], color="#d62728", label="muertos", animated=True)
    l_trap, = ax_c.plot([], [], color="#ff7f0e", label="atrapados", animated=True)
    l_fire, = ax_c.plot([], [], color="#7f7f7f", ls="--", label="incendios", animated=True)
    ax_c.legend(fontsize=7, loc="upper left")
    ax_c.set_title("Civiles e incendios", fontsize=9)
    ax_c.set_xlim(0, cfg.horizon)
    ax_c.set_ylim(0, max(cfg.n_civilians * 1.5, 40))
    ax_c.tick_params(labelsize=7)

    l_H, = ax_h.plot([], [], color="#9467bd", animated=True)
    ax_h.set_title("Entropía H(b_t) del agente seleccionado [bits]", fontsize=9)
    ax_h.set_xlim(0, cfg.horizon)
    ax_h.set_ylim(0, max(10.0, sim.agents[0].belief.entropy() * 1.2))
    ax_h.tick_params(labelsize=7)

    def civ_colors(hps):
        hps = np.clip(np.asarray(hps, float) / 100, 0, 1)
        return np.stack([1 - hps, hps, np.zeros_like(hps)], 1) if len(hps) else np.zeros((0, 3))

    sim_lock = threading.Lock()
    artists = [im_w, im_b, civ_w, civ_b, agents_sc, coords_sc, *texts_w,
               sel_ring, sel_b, hud, t_w, t_b, l_res, l_dead, l_trap, l_fire, l_H]

    def draw(blocking: bool = True):
        if not sim_lock.acquire(blocking=blocking):
            return artists
        try:
            a = sim.agents[state["sel"]]
            cur_tick = w.tick
            img_w_data = world_rgb(w)
            img_b_data = belief_rgb(a.belief, w)
            ent = a.belief.entropy()
            trapped = [(c.pos[1], c.pos[0], c.hp) for c in w.civilians if c.status == "trapped"]
            known = [(k, v[0][1], v[0][0], v[1], a.belief.presence.get(k, 0.99))
                     for k, v in a.belief.civs.items()]
            ag_coords = np.array([[ag.pos[1], ag.pos[0]] for ag in sim.agents])
            co_coords = (np.array([[co.pos[1], co.pos[0]] for co in sim.coordinators])
                         if sim.coordinators else np.zeros((0, 2)))
            all_coords = [(ag.pos[1], ag.pos[0]) for ag in sim.agents + sim.coordinators]
            sel_pos = [[a.pos[1], a.pos[0]]]
            h = dict(sim.history[-1]) if sim.history else None
            a_info = (a.id, a.role, a.mode, a.task if a.task else "—", a.fuel, a.water, len(a.load))
        finally:
            sim_lock.release()

        im_w.set_data(img_w_data)
        im_b.set_data(img_b_data)
        civ_w.set_offsets(np.array([[x, y] for x, y, _ in trapped]) if trapped else np.zeros((0, 2)))
        civ_w.set_facecolors(civ_colors([hp for _, _, hp in trapped]))

        civ_b.set_offsets(np.array([[x, y] for _, x, y, _, _ in known]) if known else np.zeros((0, 2)))
        cols = civ_colors([hp for _, _, _, hp, _ in known])
        if len(cols):
            alpha = np.array([pr for _, _, _, _, pr in known])[:, None]
            cols = np.hstack([cols, 0.25 + 0.75 * alpha])
        civ_b.set_facecolors(cols)

        agents_sc.set_offsets(ag_coords)
        if len(co_coords):
            coords_sc.set_offsets(co_coords)
        for txt, pos in zip(texts_w, all_coords):
            txt.set_position(pos)

        sel_ring.set_offsets(sel_pos)
        sel_b.set_offsets(sel_pos)
        aid, role, mode, task, fuel, water, load_len = a_info
        t_w.set_text(f"Mundo real  ·  política {cfg.policy}  ·  tick {cur_tick}/{cfg.horizon}")
        t_b.set_text(f"Creencia del agente {aid} ({role})  ·  H = {ent:.1f} bits")

        if h and (not hist["t"] or hist["t"][-1] != cur_tick):
            hud.set_text(f"rescatados {h['rescued']:>3}   muertos {h['dead']:>3}   atrapados {h['trapped']:>3}   "
                         f"incendios {h['fires']:>2}   quemados {h['burned']:>2}   calles bloq. {h['blocked']:>3}   "
                         f"msgs {h['msgs']} (perdidos {h['msgs_lost']})\n"
                         f"agente {aid} ({role}): modo={mode} "
                         f"tarea={task} comb={fuel:.0f} agua={water:.0f} carga={load_len}")
            hist["t"].append(cur_tick)
            for k in ("rescued", "dead", "trapped", "fires"):
                hist[k].append(h[k])
            hist["H"].append(ent)
            l_res.set_data(hist["t"], hist["rescued"])
            l_dead.set_data(hist["t"], hist["dead"])
            l_trap.set_data(hist["t"], hist["trapped"])
            l_fire.set_data(hist["t"], hist["fires"])
            l_H.set_data(hist["t"], hist["H"])
        return artists

    stop_event = threading.Event()
    render_state = {"last_tick": -1, "last_sel": -1}

    def sim_worker():
        while not stop_event.is_set() and not sim.done:
            if state["paused"] and not state["step_once"]:
                time.sleep(0.02)
                continue
            t0 = time.perf_counter()
            steps = 1 if state["step_once"] else state["speed"]
            for _ in range(steps):
                if sim.done or stop_event.is_set():
                    break
                with sim_lock:
                    sim.step()
            state["step_once"] = False
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.005, (interval_ms / 1000.0) - elapsed))

    def init_anim():
        return draw(blocking=True)

    def update_interactive(_):
        if w.tick == render_state["last_tick"] and state["sel"] == render_state["last_sel"]:
            return artists
        render_state["last_tick"] = w.tick
        render_state["last_sel"] = state["sel"]
        return draw(blocking=False)

    def update_export(_):
        if not state["paused"] or state["step_once"]:
            for _ in range(1 if state["step_once"] else state["speed"]):
                sim.step()
            state["step_once"] = False
        return draw(blocking=True)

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

    if save and save.endswith(".png"):
        for i in range(n_frames):
            update_export(i)
        fig.savefig(save, dpi=110)
        plt.close(fig)
        return sim

    if save:
        from matplotlib.animation import PillowWriter
        anim = FuncAnimation(fig, update_export, init_func=init_anim, frames=n_frames,
                             interval=interval_ms, blit=True, repeat=False)
        anim.save(save, writer=PillowWriter(fps=max(1, 1000 // interval_ms)), dpi=80)
        plt.close(fig)
        return sim

    worker = threading.Thread(target=sim_worker, daemon=True)
    worker.start()
    anim = FuncAnimation(fig, update_interactive, init_func=init_anim,
                         interval=60, blit=True, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop_event.set()
        worker.join(timeout=1.0)
    return sim