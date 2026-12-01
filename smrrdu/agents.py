"""Agentes heterogéneos y las tres arquitecturas de decisión.

Roles: ambulancia, bombero, unidad de escombros (móviles) y coordinador de
sector (estático).

Arquitecturas (Sección III del informe):
* S1 – reactiva pura: reglas por prioridad + búsqueda en anchura sobre la
  memoria; la última observación se toma como verdad; difunde lo que ve.
* S2 – MDP centralizado con observabilidad total: un planificador central
  conoce el estado real, asigna tareas (método húngaro) y cada agente sigue
  la política de Value/Policy Iteration sobre el mapa real.
* S3 – híbrida por capas (InteRRaP / TouringMachines):
    1. capa reactiva: veta movimientos hacia celdas bloqueadas o peligrosas;
    2. capa de planificación local: creencia bayesiana b_t + VI/PI (QMDP);
    3. capa cooperativa: coordinadores de sector fusionan observaciones y
       asignan tareas con Contract-Net sobre un canal con pérdidas.
"""
from __future__ import annotations

import numpy as np

from . import comms as C
from .belief import Belief
from .planning import ACTIONS, GridMDP, bfs_distances, bfs_next_step
from .world import BUILDING, DEPOT, BASE, REFUGE, World

ROLE_KIND = {"ambulance": "rescue", "firefighter": "fire", "debris": "clear"}
ROLE_LETTER = {"ambulance": "A", "firefighter": "B", "debris": "E", "coordinator": "C"}
TASK_TTL = 30          # ticks antes de reabrir una tarea asignada sin terminar
COMMIT_WAIT = 2        # ticks para recibir la confirmación del agente


# ============================================================================ tareas
def task_list(belief: Belief, kind: str, world: World):
    """Tareas visibles en la creencia: [(task, objetivo, valor)]."""
    out = []
    if kind == "rescue":
        for cid, (pos, hp, t) in belief.civs.items():
            w_p = belief.presence.get(cid, 0.99)
            out.append((("rescue", cid), pos, w_p * (4.0 + 4.0 * (1 - min(max(hp, 0), 100) / 100))))
    elif kind == "fire":
        civ_cells = {pos for pos, _, _ in belief.civs.values()}
        for r, c in np.argwhere((belief.pf > 0.5) & ~belief.burned):
            pos = (int(r), int(c))
            near = sum(1 for p in civ_cells if abs(p[0] - r) <= 1 and abs(p[1] - c) <= 1)
            out.append((("fire", pos), pos, 2.0 + 2.0 * belief.pf[pos] + 1.5 * min(near, 3)))
    elif kind == "clear":
        hot = [pos for pos, _, _ in belief.civs.values()] + world.refuges + world.depots
        for r, c in np.argwhere(belief.pb > 0.5):
            pos = (int(r), int(c))
            crit = any(abs(h[0] - r) + abs(h[1] - c) <= 4 for h in hot)
            out.append((("clear", pos), pos, 1.5 + 2.0 * crit))
    return out


def task_alive(belief: Belief, task) -> bool:
    kind, key = task
    if kind == "rescue":
        return key in belief.civs
    if kind == "fire":
        return belief.pf[key] > 0.3 and not belief.burned[key]
    return belief.pb[key] > 0.3


def task_target(belief: Belief, task):
    kind, key = task
    return belief.civs[key][0] if kind == "rescue" else key


# ============================================================================ agente móvil
class Agent:
    def __init__(self, aid: int, role: str, pos, world: World, mdp: GridMDP, bus: C.MessageBus, policy: str):
        cfg = world.cfg
        self.id, self.role, self.pos = aid, role, pos
        self.world, self.mdp, self.bus, self.policy = world, mdp, bus, policy
        self.kind = ROLE_KIND[role]
        self.fuel = cfg.fuel_max
        self.water = cfg.water_max if role == "firefighter" else 0.0
        self.load: list[int] = []
        mode = {"S1": "naive", "S2": "oracle", "S3": "bayes"}[policy]
        self.belief = Belief(world, mode=mode)
        self.task = None
        self.task_tick = -1
        self.taken: dict = {}          # tareas asignadas a otros (según el coordinador)
        self.V = None
        self.Q = None
        self.plan_tick = -999
        self.plan_sig = None
        self.last_action = ("wait",)
        self._dist = None
        self.mode = "idle"
        self.stats = {"moves": 0, "fuel_used": 0.0, "water_used": 0.0, "bumps": 0, "vetoes": 0,
                      "plans": 0, "vi_iters": 0}

    # ------------------------------------------------------------------ percepción
    def perceive(self):
        w = self.world
        if self.policy == "S2":
            self.belief.sync_oracle()
            return None
        obs = w.observe(self.pos)
        self.belief.predict()
        self.belief.update(obs)
        return obs

    # ------------------------------------------------------------------ necesidades de recursos
    def resource_goal(self):
        cfg = self.world.cfg
        if self.role == "ambulance":
            if len(self.load) >= cfg.capacity:
                return "unload"
            if self.load and not any(True for _ in self._own_tasks()):
                return "unload"
        if self.role == "firefighter" and self.water <= 0:
            return "refill"
        if self.fuel < 0.25 * cfg.fuel_max:
            stations = self.world.depots + self.world.bases
            d = bfs_distances(self._passable(), stations)[self.pos]
            if d == np.inf or self.fuel < 1.3 * d + 10:
                return "refuel"
        if self.role == "ambulance" and self.load:
            civ_hp = [self.world.civilians[c].hp for c in self.load]
            if min(civ_hp) < 25:
                return "unload"
        return None

    def _passable(self):
        return self.world.passable_static & ~self.belief.blocked_mask()

    def _own_tasks(self):
        return task_list(self.belief, self.kind, self.world)

    # ------------------------------------------------------------------ acción local inmediata
    def local_action(self, goal):
        """Acciones que no requieren moverse (rescatar, apagar, despejar, descargar, recargar)."""
        w, cfg, b = self.world, self.world.cfg, self.belief
        here = w.cell[self.pos]
        if here == REFUGE and self.load:
            return ("unload",)
        if here in (DEPOT, BASE) and (self.fuel < 0.9 * cfg.fuel_max or
                                      (self.role == "firefighter" and self.water < cfg.water_max)):
            if goal in ("refuel", "refill") or self.fuel < 0.6 * cfg.fuel_max or \
                    (self.role == "firefighter" and self.water < 0.5 * cfg.water_max):
                if here == DEPOT or goal == "refuel":
                    return ("refill",)
        if goal in ("refuel", "refill", "unload"):
            return None
        nbrs = list(w.neighbors4(self.pos))
        prefer = task_target(b, self.task) if self.task and task_alive(b, self.task) else None
        if self.role == "ambulance" and len(self.load) < cfg.capacity:
            cands = [(cid, pos, hp) for cid, (pos, hp, t) in b.civs.items() if pos in nbrs]
            if cands:
                cands.sort(key=lambda x: (x[1] != prefer, x[2]))
                return ("rescue", cands[0][0])
        if self.role == "firefighter" and self.water > 0:
            cands = [p for p in nbrs if w.cell[p] == BUILDING and b.pf[p] > 0.5 and not b.burned[p]]
            if cands:
                cands.sort(key=lambda p: (p != prefer, -b.pf[p]))
                return ("extinguish", cands[0])
        if self.role == "debris":
            cands = [p for p in nbrs if b.pb[p] > 0.5]
            if cands:
                cands.sort(key=lambda p: p != prefer)
                return ("clear", cands[0])
        return None

    # ------------------------------------------------------------------ capa reactiva
    def reactive_filter(self, ranked):
        """Recorre las acciones en orden de preferencia y veta las inseguras."""
        b, w = self.belief, self.world
        for a in ranked:
            dr, dc = ACTIONS[a]
            if (dr, dc) == (0, 0):
                return a
            nxt = (self.pos[0] + dr, self.pos[1] + dc)
            if not w.inside(*nxt) or not w.passable_static[nxt]:
                continue
            if b.pb[nxt] > 0.5:                                  # bloqueo percibido
                self.stats["vetoes"] += 1
                continue
            if self.role != "firefighter":                       # peligro de derrumbe por fuego
                danger = any(w.cell[p] == BUILDING and b.pf[p] > 0.8 and w.fire[p] > 0.85
                             for p in w.neighbors4(nxt))
                if danger:
                    self.stats["vetoes"] += 1
                    continue
            return a
        return 4

    # ------------------------------------------------------------------ capa deliberativa (VI / PI)
    def reward_grid(self, goal):
        w, cfg, b = self.world, self.world.cfg, self.belief
        R = np.zeros((w.n, w.n))

        def put(target, v, at_cell=False):
            cells = [target] if at_cell else w.access_cells(target)
            for p in cells:
                if b.pb[p] <= 0.5 and v > R[p]:
                    R[p] = v

        if goal == "unload":
            for p in w.refuges:
                put(p, 8.0, at_cell=True)
            return R
        if goal == "refill":
            for p in w.depots:
                put(p, 8.0, at_cell=True)
            return R
        if goal == "refuel":
            for p in w.depots + w.bases:
                put(p, 8.0, at_cell=True)
            return R
        tasks = self._own_tasks()
        if self.policy == "S2":
            tasks = [t for t in tasks if t[0] == self.task] if self.task else tasks
        for task, target, v in tasks:
            if task == self.task:
                v *= 3.0
            elif task in self.taken:
                v *= 0.15
            put(target, v)
        if self.role == "ambulance" and self.load:
            for p in w.refuges:
                put(p, 3.0 + 2.0 * len(self.load), at_cell=True)
        if R.max() <= 0 and self.policy == "S3":     # explorar: ir donde la entropía es alta
            H = b.entropy_map()
            k = cfg.sensor_radius
            pad = np.pad(H, k)
            box = sum(np.roll(np.roll(pad, dr, 0), dc, 1)[k:-k, k:-k]
                      for dr in range(-k, k + 1) for dc in range(-k, k + 1))
            box = np.where(w.passable_static & (b.pb <= 0.5), box, 0.0)
            if box.max() > 0:
                box = box / box.max()
                r0, c0 = self.pos
                box[max(0, r0 - k):r0 + k + 1, max(0, c0 - k):c0 + k + 1] = 0.0
                R = np.where(box > 0.6, cfg.explore_bonus * box, 0.0)
        R[self.pos] = 0.0
        return R

    def deliberate(self, goal, force=False):
        cfg = self.world.cfg
        sig = (goal, self.task)
        stale = self.world.tick - self.plan_tick >= cfg.replan_every
        if force or stale or sig != self.plan_sig or self.Q is None:
            R = self.reward_grid(goal)
            pb = self.belief.pb if self.policy != "S2" else self.world.blocked.astype(float)
            V0 = self.V if sig == self.plan_sig else None
            self.V, self.Q, it = self.mdp.solve(cfg.planner, pb, R, cfg.gamma, slip=cfg.slip, eps=cfg.vi_eps, V0=V0)
            self.plan_tick, self.plan_sig = self.world.tick, sig
            self.stats["plans"] += 1
            self.stats["vi_iters"] += it
            self._R_max = R.max()
        ranked, q = self.mdp.ranked_actions(self.Q, self.pos)
        if self._R_max <= 0:
            return 4
        return self.reactive_filter(ranked)

    # ------------------------------------------------------------------ S1: reglas reactivas
    def reactive_rules(self, goal):
        w, b = self.world, self.belief
        passable = self._passable()
        if goal == "unload":
            goals = w.refuges
        elif goal == "refill":
            goals = w.depots
        elif goal == "refuel":
            goals = w.depots + w.bases
        else:
            goals = []
            for task, target, v in self._own_tasks():
                goals += [p for p in w.access_cells(target)]
            if self.role == "ambulance" and self.load:
                goals += w.refuges
        if goals:
            step, d = bfs_next_step(passable, self.pos, goals)
            if step is not None and step != (0, 0):
                return ACTIONS.index(step)
        # explorar: la celda no vista más cercana
        unseen = [tuple(p) for p in np.argwhere((b.t_obs < 0) & passable)]
        if unseen:
            step, d = bfs_next_step(passable, self.pos, unseen)
            if step is not None and step != (0, 0):
                return ACTIONS.index(step)
        moves = [a for a in range(4) if w.inside(self.pos[0] + ACTIONS[a][0], self.pos[1] + ACTIONS[a][1])
                 and passable[self.pos[0] + ACTIONS[a][0], self.pos[1] + ACTIONS[a][1]]]
        return int(w.rng.choice(moves)) if moves else 4

    # ------------------------------------------------------------------ ciclo de decisión
    def decide(self):
        self._dist = None
        if self.task and not task_alive(self.belief, self.task):
            self._finish_task()
        goal = self.resource_goal()
        self.mode = goal or ("task" if self.task else "free")
        act = self.local_action(goal)
        if act is not None:
            return act
        if self.policy == "S1":
            a = self.reactive_rules(goal)
            a = self.reactive_filter([a, 4]) if a != 4 else 4
        else:
            a = self.deliberate(goal)
        return ("move", a)

    def _finish_task(self):
        if self.task is not None and self.policy == "S3":
            coord = self.world_coordinator()
            if coord is not None:
                self.bus.send(C.Message(C.INFORM, self.id, coord, {"done": self.task}, self.world.tick))
        self.task = None

    # ------------------------------------------------------------------ comunicación
    def world_coordinator(self):
        return self._coord_ids[self.world.sector_of(self.pos, self.world.cfg.n_sectors)] if hasattr(self, "_coord_ids") else None

    def send_observation(self, obs, peers):
        if obs is None:
            return
        content = {"obs": obs, "pos": self.pos, "role": self.role}
        if self.policy == "S3":
            self.bus.send(C.Message(C.INFORM, self.id, self.world_coordinator(), content, self.world.tick))
        elif self.policy == "S1":
            for p in peers:
                if p != self.id:
                    self.bus.send(C.Message(C.INFORM, self.id, p, content, self.world.tick))

    def handle_messages(self):
        self._dist = None
        for m in self.bus.receive(self.id):
            if m.performative == C.INFORM and "obs" in m.content:          # S1: difusión
                self.belief.update(m.content["obs"])
            elif m.performative == C.INFORM and "belief" in m.content:     # S3: creencia fusionada
                self.belief.merge(m.content["belief"])
                self.taken = {t: a for t, a in m.content["taken"].items() if a != self.id}
            elif m.performative == C.CFP:
                offers = {}
                for task, target, value, hp in m.content["tasks"]:
                    if task[0] == "rescue" and task[1] not in self.belief.closed \
                            and task[1] not in self.belief.civs:
                        self.belief.civs[task[1]] = (target, hp, m.tick)
                    u = self.bid(task, value)
                    if u is not None:
                        offers[task] = u
                perf = C.PROPOSE if offers else C.REFUSE
                self.bus.send(C.Message(perf, self.id, m.sender, {"offers": offers}, self.world.tick))
            elif m.performative == C.ACCEPT:
                if self.task is None:
                    self.task, self.task_tick = m.content["task"], self.world.tick
                    self.bus.send(C.Message(C.INFORM, self.id, m.sender, {"commit": self.task}, self.world.tick))
                else:
                    self.bus.send(C.Message(C.FAILURE, self.id, m.sender, {"task": m.content["task"]}, self.world.tick))

    def bid(self, task, value):
        """Utilidad esperada de la tarea para Contract-Net: valor·γ^d (None = rechazar)."""
        cfg = self.world.cfg
        if self.task is not None or self.resource_goal() is not None:
            return None
        if task[0] == "rescue" and task[1] not in self.belief.civs:
            return None
        target = task_target(self.belief, task)
        acc = self.world.access_cells(target)
        if self._dist is None:
            self._dist = {}
        key = tuple(acc)
        if key not in self._dist:
            self._dist[key] = bfs_distances(self._passable(), acc)[self.pos] if acc else np.inf
        d = self._dist[key]
        if d == np.inf:
            return None
        if task[0] == "rescue":       # ¿llega con vida? (salud estimada al llegar)
            hp = self.belief.civs[task[1]][1]
            if hp - cfg.delta * 3 * (d + cfg.rescue_ticks) <= 0 and hp - cfg.delta * (d + cfg.rescue_ticks) <= 0:
                return None
        return float(value * cfg.gamma ** d)


# ============================================================================ coordinador de sector (S3)
class Coordinator:
    def __init__(self, aid, sector, pos, world: World, bus: C.MessageBus):
        self.id, self.sector, self.pos = aid, sector, pos
        self.role = "coordinator"
        self.world, self.bus = world, bus
        self.belief = Belief(world, mode="bayes")
        self.taken: dict = {}            # task -> (agent_id, tick)
        self.agent_pos: dict = {}        # último reporte de posición de cada agente
        self.agent_role: dict = {}
        self.peers: list[int] = []
        self.stats = {"cfp": 0, "awards": 0}

    def step(self, agents_by_id):
        w = self.world
        self.belief.predict()
        for m in self.bus.receive(self.id):
            if m.performative == C.INFORM and "obs" in m.content:
                self.belief.update(m.content["obs"])
                self.agent_pos[m.sender] = m.content["pos"]
                self.agent_role[m.sender] = m.content["role"]
            elif m.performative == C.INFORM and "done" in m.content:
                self.taken.pop(m.content["done"], None)
            elif m.performative == C.INFORM and "commit" in m.content:
                t = m.content["commit"]
                if t in self.taken and self.taken[t][0] == m.sender:
                    self.taken[t] = (m.sender, self.taken[t][1], True)
            elif m.performative == C.INFORM and "peer_belief" in m.content:
                self.belief.merge(m.content["peer_belief"])
            elif m.performative == C.FAILURE:
                t = m.content["task"]
                if t in self.taken and self.taken[t][0] == m.sender:
                    self.taken.pop(t)
        # expirar asignaciones viejas o tareas que ya no existen
        for t, (a, tk, ok) in list(self.taken.items()):
            if w.tick - tk > TASK_TTL or not task_alive(self.belief, t) or (not ok and w.tick - tk > COMMIT_WAIT):
                self.taken.pop(t)
        # compartir creencia con los demás coordinadores y con los agentes del sector
        if w.tick % w.cfg.share_every == 0:
            snap = self.belief.snapshot()
            for p in self.peers:
                self.bus.send(C.Message(C.INFORM, self.id, p, {"peer_belief": snap}, w.tick))
        if w.tick % w.cfg.share_every == 0:
            snap = self.belief.snapshot()
            taken = {t: a for t, (a, _, ok) in self.taken.items() if ok}
            for aid, pos in self.agent_pos.items():
                if w.sector_of(pos, w.cfg.n_sectors) == self.sector:
                    self.bus.send(C.Message(C.INFORM, self.id, aid, {"belief": snap, "taken": taken}, w.tick))
        if w.cfg.contract_net:
            self.contract_net(agents_by_id)

    def contract_net(self, agents_by_id):
        """FIPA Contract-Net con CFP de varias tareas.

        1. CFP: el coordinador anuncia las tareas abiertas de su sector.
        2. PROPOSE/REFUSE: cada agente libre oferta la utilidad esperada
           valor·γ^d de cada tarea (o rechaza).
        3. ACCEPT/REJECT: se adjudican las parejas agente-tarea de mayor
           utilidad (voraz, una tarea por agente).
        Todos los mensajes pueden perderse (p_loss).
        """
        w = self.world
        for kind, role in (("rescue", "ambulance"), ("fire", "firefighter"), ("clear", "debris")):
            open_tasks = [(t, tgt, v) for t, tgt, v in task_list(self.belief, kind, w)
                          if t not in self.taken and w.sector_of(tgt, w.cfg.n_sectors) == self.sector]
            if not open_tasks:
                continue
            open_tasks.sort(key=lambda x: -x[2])
            open_tasks = open_tasks[:6]
            payload = [(t, tgt, v, self.belief.civs[t[1]][1] if kind == "rescue" else None)
                       for t, tgt, v in open_tasks]
            near = [a for a, r in self.agent_role.items() if r == role
                    and self._sector_dist(w.sector_of(self.agent_pos[a], w.cfg.n_sectors)) <= 1]
            for a in near:
                self.stats["cfp"] += 1
                self.bus.send(C.Message(C.CFP, self.id, a, {"tasks": payload}, w.tick))
                agents_by_id[a].handle_messages()          # el agente responde en el mismo tick
            bids = []
            for m in self.bus.receive(self.id):
                if m.performative == C.PROPOSE:
                    bids += [(u, m.sender, t) for t, u in m.content["offers"].items()]
                elif m.performative == C.INFORM and "obs" in m.content:
                    self.belief.update(m.content["obs"])
                elif m.performative == C.INFORM and "commit" in m.content:
                    t = m.content["commit"]
                    if t in self.taken and self.taken[t][0] == m.sender:
                        self.taken[t] = (m.sender, self.taken[t][1], True)
                elif m.performative == C.INFORM and "done" in m.content:
                    self.taken.pop(m.content["done"], None)
                elif m.performative == C.FAILURE:
                    t = m.content["task"]
                    if t in self.taken and self.taken[t][0] == m.sender:
                        self.taken.pop(t)
            bids.sort(key=lambda x: -x[0])
            used_agents, used_tasks, bidders = set(), set(), {b[1] for b in bids}
            for u, a, t in bids:
                if a in used_agents or t in used_tasks:
                    continue
                self.bus.send(C.Message(C.ACCEPT, self.id, a, {"task": t}, w.tick))
                self.taken[t] = (a, w.tick, False)
                used_agents.add(a)
                used_tasks.add(t)
                self.stats["awards"] += 1
                agents_by_id[a].handle_messages()
            for a in bidders - used_agents:
                self.bus.send(C.Message(C.REJECT, self.id, a, {}, w.tick))

    def _sector_dist(self, other):
        k = int(round(np.sqrt(self.world.cfg.n_sectors)))
        return max(abs(other // k - self.sector // k), abs(other % k - self.sector % k))


# ============================================================================ planificador central (S2)
def central_assignment(agents, world: World):
    """Asignación óptima agente→tarea por rol con el método húngaro (estado real)."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # pragma: no cover - alternativa voraz
        linear_sum_assignment = None
    passable = world.passable_static & ~world.blocked
    for role, kind in ROLE_KIND.items():
        team = [a for a in agents if a.role == role and a.resource_goal() is None]
        if not team:
            continue
        tasks = task_list(team[0].belief, kind, world)
        if not tasks:
            for a in team:
                a.task = None
            continue
        dists = []
        for task, target, v in tasks:
            acc = world.access_cells(target)
            dists.append(bfs_distances(passable, acc) if acc else np.full((world.n, world.n), np.inf))
        cost = np.zeros((len(team), len(tasks)))
        for i, a in enumerate(team):
            for j, (task, target, v) in enumerate(tasks):
                d = dists[j][a.pos]
                cost[i, j] = 1e6 if d == np.inf else d - 3.0 * v
        if linear_sum_assignment is not None:
            rows, cols = linear_sum_assignment(cost)
        else:
            rows, cols, used = [], [], set()
            for i in range(len(team)):
                order = np.argsort(cost[i])
                j = next((j for j in order if j not in used), None)
                if j is not None:
                    rows.append(i), cols.append(j), used.add(j)
        assigned = set()
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e5:
                team[i].task = tasks[j][0]
                assigned.add(i)
        for i, a in enumerate(team):
            if i not in assigned:
                a.task = None
