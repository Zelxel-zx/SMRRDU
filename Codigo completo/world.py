"""Entorno estocástico: ciudad en grilla, réplicas, fuego, civiles y sensores.

Convenciones
------------
* Coordenadas ``(fila, columna)``.
* Tipos de celda: ROAD, BUILDING, REFUGE, DEPOT, BASE. Todas menos BUILDING
  son transitables, salvo que estén bloqueadas por escombros.
* Los civiles están dentro de edificios; se atienden desde una calle vecina
  (celda de acceso). Lo mismo para incendios. Un escombro se despeja desde
  una celda vecina transitable.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Config

ROAD, BUILDING, REFUGE, DEPOT, BASE = 0, 1, 2, 3, 4
DIRS4 = [(-1, 0), (1, 0), (0, 1), (0, -1)]
DIRS8 = DIRS4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]


@dataclass
class Civilian:
    id: int
    pos: tuple
    hp: float
    t_trapped: int
    status: str = "trapped"         # trapped | carried | rescued | dead
    progress: int = 0               # ticks de extracción acumulados
    t_pickup: int | None = None
    t_end: int | None = None


@dataclass
class Observation:
    """Lo que un agente percibe en un tick (con ruido)."""
    cells: np.ndarray               # (k, 2) celdas dentro del radio
    z_block: np.ndarray             # (k,) bool: ¿parece bloqueada? (solo calles)
    z_fire: np.ndarray              # (k,) bool: ¿parece en llamas? (solo edificios)
    burned: np.ndarray              # (k,) bool: edificio destruido (siempre visible)
    civilians: list = field(default_factory=list)   # [(id, pos, hp_ruidoso)]
    tick: int = 0


class World:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng                                   # escenario inicial
        # Números aleatorios comunes: la dinámica del tick t usa su propio generador,
        # de modo que S1, S2 y S3 enfrentan las mismas réplicas e igniciones.
        self.sensor_rng = np.random.default_rng([cfg.seed, 99])
        n = cfg.size
        self.n = n
        self.tick = 0
        # --- trazado urbano: calles cada 3 filas/columnas, manzanas 2x2
        idx = np.arange(n)
        road = (idx[:, None] % 3 == 0) | (idx[None, :] % 3 == 0)
        self.cell = np.where(road, ROAD, BUILDING).astype(np.int8)
        mid = (n // 3 // 2) * 3
        far = ((n - 1) // 3) * 3
        self.refuges = [(mid, mid)]
        self.depots = [(3, far - 3 if far >= 6 else far), (far - 3 if far >= 6 else far, 3)]
        self.bases = [(0, 0), (far, far)]
        for (r, c) in self.refuges:
            self.cell[r, c] = REFUGE
        for (r, c) in self.depots:
            self.cell[r, c] = DEPOT
        for (r, c) in self.bases:
            self.cell[r, c] = BASE
        self.passable_static = self.cell != BUILDING
        self.special = np.isin(self.cell, [REFUGE, DEPOT, BASE])
        self.buildings = np.argwhere(self.cell == BUILDING)
        self.n_buildings = len(self.buildings)

        # --- estado dinámico
        self.blocked = np.zeros((n, n), bool)
        self.debris_work = np.zeros((n, n), np.int16)
        self.fire = np.zeros((n, n), float)      # intensidad 0..1 (0 = sin fuego)
        self.burned = np.zeros((n, n), bool)
        self.civilians: list[Civilian] = []
        self.events: list[tuple] = []            # (tick, tipo, info)
        self.occupied: set = set()               # celdas con agentes (se actualiza en sim)

        # --- sismo principal
        roads = np.argwhere((self.cell == ROAD))
        k = int(cfg.initial_block * len(roads))
        for i in rng.choice(len(roads), size=k, replace=False):
            self._block(tuple(roads[i]))
        for i in rng.choice(self.n_buildings, size=cfg.initial_fires, replace=False):
            r, c = self.buildings[i]
            self.fire[r, c] = 0.2
        for _ in range(cfg.n_civilians):
            r, c = self.buildings[rng.integers(self.n_buildings)]
            self._spawn_civilian((int(r), int(c)), hp=rng.uniform(40, 100))

    # ------------------------------------------------------------------ utilidades
    def inside(self, r, c):
        return 0 <= r < self.n and 0 <= c < self.n

    def neighbors4(self, pos):
        r, c = pos
        for dr, dc in DIRS4:
            if self.inside(r + dr, c + dc):
                yield (r + dr, c + dc)

    def is_free(self, pos):
        r, c = pos
        return self.passable_static[r, c] and not self.blocked[r, c]

    def access_cells(self, target):
        """Celdas transitables (estáticamente) vecinas a un objetivo."""
        return [p for p in self.neighbors4(target) if self.passable_static[p]]

    def sector_of(self, pos, n_sectors=4):
        k = int(round(np.sqrt(n_sectors)))
        r, c = pos
        return min(r * k // self.n, k - 1) * k + min(c * k // self.n, k - 1)

    def _block(self, pos):
        r, c = pos
        if self.cell[r, c] == ROAD and pos not in self.occupied:
            self.blocked[r, c] = True
            self.debris_work[r, c] = self.cfg.clear_ticks

    def _spawn_civilian(self, pos, hp):
        civ = Civilian(id=len(self.civilians), pos=pos, hp=float(hp), t_trapped=self.tick)
        self.civilians.append(civ)
        return civ

    def civilians_at(self, pos):
        return [c for c in self.civilians if c.pos == pos and c.status == "trapped"]

    # ------------------------------------------------------------------ dinámica
    def step_dynamics(self):
        """Avanza réplicas, fuego y salud de los civiles un tick."""
        cfg = self.cfg
        self.tick += 1
        trng = np.random.default_rng([cfg.seed, self.tick])
        U_fire, U_collapse = trng.random((self.n, self.n)), trng.random((self.n, self.n))
        # --- fuego (E2): autómata celular estocástico, vectorizado
        I = np.where(self.fire > 0, self.fire, 0.0)
        pad = np.pad(I, 2)
        q = np.ones_like(I)
        for dr, dc in DIRS8:
            q *= 1 - cfg.p_f * pad[2 + dr:2 + dr + self.n, 2 + dc:2 + dc + self.n]
        for dr, dc in DIRS4:   # salto a través de la calle
            q *= 1 - 0.3 * cfg.p_f * pad[2 + 2 * dr:2 + 2 * dr + self.n, 2 + 2 * dc:2 + 2 * dc + self.n]
        candidates = (self.cell == BUILDING) & (self.fire == 0) & ~self.burned
        ignite = candidates & (U_fire < 1 - q)
        self.fire = np.where(self.fire > 0, np.minimum(1.0, self.fire + cfg.fire_growth), self.fire)
        for r, c in np.argwhere(self.fire >= 1.0):
            self._burn_out((int(r), int(c)), U_collapse)
        self.fire[ignite] = 0.1

        # --- réplica (E1)
        if trng.random() < cfg.p_r:
            self._aftershock(trng)

        # --- salud de civiles (E4)
        for civ in self.civilians:
            if civ.status == "trapped":
                factor = 3.0 if self.fire[civ.pos] > 0 else 1.0
                civ.hp -= cfg.delta * factor
            elif civ.status == "carried":
                civ.hp -= cfg.delta * 0.3
            if civ.status in ("trapped", "carried") and civ.hp <= 0:
                civ.status, civ.hp, civ.t_end = "dead", 0.0, self.tick

    def _burn_out(self, pos, U):
        """Edificio consumido: colapsa, mata a quienes siguen dentro y bloquea calles."""
        self.fire[pos] = 0.0
        self.burned[pos] = True
        for civ in self.civilians_at(pos):
            civ.status, civ.hp, civ.t_end = "dead", 0.0, self.tick
        for p in self.neighbors4(pos):
            if U[p] < 0.5:
                self._block(p)
        self.events.append((self.tick, "colapso", (int(pos[0]), int(pos[1]))))

    def _aftershock(self, rng):
        cfg = self.cfg
        er, ec = int(rng.integers(self.n)), int(rng.integers(self.n))
        R = cfg.aftershock_radius
        for r in range(max(0, er - R), min(self.n, er + R + 1)):
            for c in range(max(0, ec - R), min(self.n, ec + R + 1)):
                d = max(abs(r - er), abs(c - ec))
                w = 1.0 - d / (R + 1)
                if self.cell[r, c] == ROAD and rng.random() < cfg.q_block * w:
                    self._block((r, c))
                elif self.cell[r, c] == BUILDING and not self.burned[r, c]:
                    if rng.random() < cfg.q_trap * w:
                        self._spawn_civilian((r, c), hp=rng.uniform(40, 90))
                    if self.fire[r, c] == 0 and rng.random() < cfg.q_ignite * w:
                        self.fire[r, c] = 0.1
        self.events.append((self.tick, "réplica", (er, ec)))

    # ------------------------------------------------------------------ percepción
    def observe(self, pos, radius=None, p_fn=None, p_fp=None, perfect=False) -> Observation:
        """Sensor ruidoso (E3): falsos negativos p_fn y falsos positivos p_fp."""
        cfg, rng = self.cfg, self.sensor_rng
        radius = cfg.sensor_radius if radius is None else radius
        p_fn = 0.0 if perfect else (cfg.p_fn if p_fn is None else p_fn)
        p_fp = 0.0 if perfect else (cfg.p_fp if p_fp is None else p_fp)
        r0, c0 = pos
        rs = np.arange(max(0, r0 - radius), min(self.n, r0 + radius + 1))
        cs = np.arange(max(0, c0 - radius), min(self.n, c0 + radius + 1))
        rr, cc = np.meshgrid(rs, cs, indexing="ij")
        rr, cc = rr.ravel(), cc.ravel()
        u1, u2 = rng.random(len(rr)), rng.random(len(rr))
        tb = self.blocked[rr, cc]
        tf = self.fire[rr, cc] > 0
        z_block = np.where(tb, u1 >= p_fn, u1 < p_fp) & (self.cell[rr, cc] == ROAD)
        z_fire = np.where(tf, u2 >= p_fn, u2 < p_fp) & (self.cell[rr, cc] == BUILDING)
        civs = []
        for civ in self.civilians:
            if civ.status == "trapped" and abs(civ.pos[0] - r0) <= radius and abs(civ.pos[1] - c0) <= radius:
                if rng.random() >= p_fn:
                    noise = 0.0 if perfect else rng.normal(0, 5)
                    civs.append((civ.id, civ.pos, max(1.0, civ.hp + noise)))
        return Observation(cells=np.stack([rr, cc], 1), z_block=z_block, z_fire=z_fire,
                           burned=self.burned[rr, cc].copy(), civilians=civs, tick=self.tick)

    # ------------------------------------------------------------------ métricas
    def reachable_from(self, src):
        """BFS sobre el mapa real (para métricas de rutas críticas)."""
        seen = np.zeros((self.n, self.n), bool)
        if not self.is_free(src):
            return seen
        q = deque([src])
        seen[src] = True
        while q:
            p = q.popleft()
            for nb in self.neighbors4(p):
                if not seen[nb] and self.is_free(nb):
                    seen[nb] = True
                    q.append(nb)
        return seen
