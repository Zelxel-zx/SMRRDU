"""Bucle de simulación y métricas de desempeño (Tabla I del informe)."""
from __future__ import annotations

import time

import numpy as np

from .agents import Agent, Coordinator, central_assignment
from .comms import MessageBus
from .config import Config
from .planning import ACTIONS, GridMDP
from .world import BUILDING, World

# Recompensa del equipo usada para medir la utilidad del episodio. Sigue la función R
# del modelo (Sección 1.5 del informe): rescate 4 + 4(1 − hp/100), incendio apagado
# 2 + 2·P(fuego) con P(fuego) = 1, escombro despejado 2,5 (punto medio de 1,5–3,5)
# y −0,02 por cada movimiento.
R_FIRE_OUT = 4.0
R_CLEAR = 2.5
R_STEP = -0.02


def rescue_reward(hp: float) -> float:
    return 4.0 + 4.0 * (1.0 - max(0.0, min(hp, 100.0)) / 100.0)


class Simulation:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.world = World(cfg, np.random.default_rng(cfg.seed))          # mismo escenario para S1/S2/S3
        self.act_rng = np.random.default_rng(cfg.seed + 10_000)            # ruido de actuación
        self.mdp = GridMDP(self.world.passable_static)
        p_loss = 0.0 if cfg.policy == "S2" else cfg.p_loss
        self.bus = MessageBus(np.random.default_rng(cfg.seed + 20_000), p_loss, log=cfg.log_msgs)
        self._r_tick = 0.0            # recompensa acumulada en el tick actual
        self.utility = 0.0            # Σ r_t
        self.disc_utility = 0.0       # Σ γ^t r_t
        self.reward_parts = {"rescue": 0.0, "fire": 0.0, "clear": 0.0, "moves": 0.0}
        self.agents: list[Agent] = []
        self.coordinators: list[Coordinator] = []
        self._spawn()
        self.history: list[dict] = []
        self.compute_ms: list[float] = []
        self.done = False

    # ------------------------------------------------------------------ creación de agentes
    def _spawn(self):
        cfg, w = self.cfg, self.world
        roles = (["ambulance"] * cfg.n_ambulances + ["firefighter"] * cfg.n_firefighters
                 + ["debris"] * cfg.n_debris)
        starts = w.bases
        for i, role in enumerate(roles):
            pos = starts[i % len(starts)]
            self.agents.append(Agent(i, role, pos, w, self.mdp, self.bus, cfg.policy))
        if cfg.policy == "S3":
            k = int(round(np.sqrt(cfg.n_sectors)))
            base = len(self.agents)
            for s in range(cfg.n_sectors):
                r = (s // k) * w.n // k + w.n // (2 * k)
                c = (s % k) * w.n // k + w.n // (2 * k)
                self.coordinators.append(Coordinator(base + s, s, (r, c), w, self.bus))
            ids = [c.id for c in self.coordinators]
            for c in self.coordinators:
                c.peers = [i for i in ids if i != c.id]
            for a in self.agents:
                a._coord_ids = ids
        self.by_id = {a.id: a for a in self.agents}
        w.occupied = {a.pos for a in self.agents}

    # ------------------------------------------------------------------ un tick
    def step(self):
        if self.done:
            return
        cfg, w = self.cfg, self.world
        t0 = time.perf_counter()
        # 1) percepción y comunicación de observaciones
        ids = [a.id for a in self.agents]
        obs = {a.id: a.perceive() for a in self.agents}
        for a in self.agents:
            a.send_observation(obs[a.id], ids)
        # 2) coordinación
        if cfg.policy == "S3":
            for c in self.coordinators:
                c.step(self.by_id)
        elif cfg.policy == "S2":
            central_assignment(self.agents, w)
        # 3) decisión
        actions = {}
        for a in self.agents:
            a.handle_messages()
            actions[a.id] = a.decide()
        self.compute_ms.append((time.perf_counter() - t0) * 1000)
        # 4) ejecución en el mundo real
        order = self.act_rng.permutation(len(self.agents))
        for i in order:
            a = self.agents[i]
            self._execute(a, actions[a.id])
            a.last_action = actions[a.id]
        w.occupied = {a.pos for a in self.agents}
        # 5) dinámica del entorno
        w.step_dynamics()
        self._record()
        if w.tick >= cfg.horizon:
            self.done = True

    def _execute(self, a: Agent, act):
        w, cfg = self.world, self.cfg
        kind = act[0]
        if kind == "move":
            dr, dc = ACTIONS[act[1]]
            if (dr, dc) == (0, 0) or a.fuel <= 0:
                return
            nxt = (a.pos[0] + dr, a.pos[1] + dc)
            if not w.inside(*nxt) or not w.passable_static[nxt]:
                return
            if w.blocked[nxt]:                       # choque: el agente aprende que está bloqueada
                a.stats["bumps"] += 1
                a.belief.pb[nxt] = 0.999 if a.belief.mode == "bayes" else 1.0
                a.belief.t_obs[nxt] = w.tick
                a.Q = None
                return
            if self.act_rng.random() < cfg.slip:     # ruido de actuación
                return
            a.pos = nxt
            a.fuel -= 1
            self._r_tick += R_STEP
            self.reward_parts["moves"] += R_STEP
            a.stats["moves"] += 1
            a.stats["fuel_used"] += 1
        elif kind == "rescue":
            civ = w.civilians[act[1]]
            if civ.status != "trapped" or abs(civ.pos[0] - a.pos[0]) + abs(civ.pos[1] - a.pos[1]) != 1 \
                    or len(a.load) >= cfg.capacity:
                a.belief.close_civilian(civ.id) if civ.status != "trapped" else None
                return
            civ.progress += 1
            if civ.progress >= cfg.rescue_ticks:
                civ.status, civ.t_pickup = "carried", w.tick
                self._r_tick += rescue_reward(civ.hp)
                self.reward_parts["rescue"] += rescue_reward(civ.hp)
                a.load.append(civ.id)
                a.belief.close_civilian(civ.id)
                if a.task == ("rescue", civ.id):
                    a._finish_task()
        elif kind == "extinguish":
            p = act[1]
            if a.water <= 0:
                return
            a.water -= 1
            a.stats["water_used"] += 1
            if w.fire[p] > 0:
                w.fire[p] = max(0.0, w.fire[p] - cfg.extinguish_power)
                if w.fire[p] == 0:
                    self._r_tick += R_FIRE_OUT
                    self.reward_parts["fire"] += R_FIRE_OUT
            if w.fire[p] == 0:
                a.belief.pf[p] = 0.001 if a.belief.mode == "bayes" else 0.0
                a.belief.t_obs[p] = w.tick
                if a.task == ("fire", p):
                    a._finish_task()
        elif kind == "clear":
            p = act[1]
            if w.blocked[p]:
                w.debris_work[p] -= 1
                if w.debris_work[p] <= 0:
                    w.blocked[p] = False
                    self._r_tick += R_CLEAR
                    self.reward_parts["clear"] += R_CLEAR
            else:
                pass
            if not w.blocked[p]:
                a.belief.set_clear(p)
                if a.task == ("clear", p):
                    a._finish_task()
        elif kind == "unload":
            for cid in a.load:
                civ = w.civilians[cid]
                if civ.status == "carried":
                    civ.status, civ.t_end = "rescued", w.tick
            a.load = []
        elif kind == "refill":
            a.fuel = cfg.fuel_max
            if a.role == "firefighter":
                a.water = cfg.water_max

    # ------------------------------------------------------------------ métricas
    def _record(self):
        w = self.world
        st = [c.status for c in w.civilians]
        reach = w.reachable_from(w.refuges[0])
        k = int(round(np.sqrt(self.cfg.n_sectors)))
        centers = [((s // k) * w.n // k + w.n // (2 * k) // 3 * 3, (s % k) * w.n // k + w.n // (2 * k) // 3 * 3)
                   for s in range(self.cfg.n_sectors)]
        route_ok = np.mean([reach[c] for c in centers])
        ents = [a.belief.entropy() for a in self.agents if a.belief.mode == "bayes"]
        r = self._r_tick
        self.utility += r
        self.disc_utility += self.cfg.gamma ** (w.tick - 1) * r
        self._r_tick = 0.0
        self.history.append({
            "tick": w.tick,
            "trapped": st.count("trapped"), "carried": st.count("carried"),
            "rescued": st.count("rescued"), "dead": st.count("dead"),
            "fires": int((w.fire > 0).sum()), "burned": int(w.burned.sum()),
            "blocked": int(w.blocked.sum()), "route_ok": float(route_ok),
            "entropy": float(np.mean(ents)) if ents else float("nan"),
            "msgs": self.bus.sent, "msgs_lost": self.bus.lost,
            "reward": r, "utility": self.utility,
        })

    def role_of(self, aid: int) -> str:
        if aid in self.by_id:
            return self.by_id[aid].role
        for c in self.coordinators:
            if c.id == aid:
                return f"coordinator_s{c.sector}"
        return "?"

    def save_message_log(self, path: str) -> int:
        """Escribe en CSV todos los mensajes enviados (requiere cfg.log_msgs = True)."""
        import csv
        if self.bus.log is None:
            raise RuntimeError("Activa cfg.log_msgs para registrar los mensajes")
        cols = ["tick", "performative", "sender", "sender_role", "receiver", "receiver_role", "content", "delivered"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            for m in self.bus.log:
                wr.writerow({**m, "sender_role": self.role_of(m["sender"]), "receiver_role": self.role_of(m["receiver"])})
        return len(self.bus.log)

    def run(self, callback=None):
        while not self.done:
            self.step()
            if callback:
                callback(self)
        return self.summary()

    def summary(self) -> dict:
        w, cfg = self.world, self.cfg
        civs = w.civilians
        total = len(civs)
        rescued = sum(c.status == "rescued" for c in civs)
        dead = sum(c.status == "dead" for c in civs)
        resp = [c.t_pickup - c.t_trapped for c in civs if c.t_pickup is not None]
        res_used = sum(a.stats["fuel_used"] + a.stats["water_used"] for a in self.agents)
        ents = [h["entropy"] for h in self.history if h["entropy"] == h["entropy"]]
        return {
            "policy": cfg.policy, "seed": cfg.seed, "gamma": cfg.gamma, "p_fn": cfg.p_fn,
            "p_loss": cfg.p_loss, "planner": cfg.planner,
            "civilians": total, "rescued": rescued, "dead": dead,
            "survival_rate": rescued / total if total else 0.0,
            "mean_response": float(np.mean(resp)) if resp else float("nan"),
            "burned_pct": 100.0 * w.burned.sum() / w.n_buildings,
            "route_avail": float(np.mean([h["route_ok"] for h in self.history])),
            "resources_per_rescue": res_used / max(rescued, 1),
            "mean_entropy": float(np.mean(ents)) if ents else float("nan"),
            "msgs_sent": self.bus.sent, "msgs_lost": self.bus.lost,
            "ms_per_tick": float(np.mean(self.compute_ms)),
            "utility": self.utility, "disc_utility": self.disc_utility,
            **{f"utility_{k}": v for k, v in self.reward_parts.items()},
            "plans": sum(a.stats["plans"] for a in self.agents),
            "vi_iters_mean": float(np.mean([a.stats["vi_iters"] / max(a.stats["plans"], 1) for a in self.agents])),
            "vetoes": sum(a.stats["vetoes"] for a in self.agents),
            "bumps": sum(a.stats["bumps"] for a in self.agents),
        }
