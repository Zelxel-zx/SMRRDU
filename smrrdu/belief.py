"""Estado de creencia factorizado b_t y su actualización bayesiana.

La creencia se factoriza por celda (supuesto de independencia):
* ``pb[r, c]`` = P(calle bloqueada)
* ``pf[r, c]`` = P(edificio en llamas)
* ``civs``     = civiles conocidos {id: (pos, hp_estimada, tick)}

Paso de predicción (modelo de transición T):
    pb ← pb + (1 − pb)·h_b             (riesgo de bloqueo por réplicas)
    pf ← 1 − (1 − pf)(1 − p_f·μ₈(pf))   (propagación esperada del fuego)

Paso de corrección (modelo de observación O, regla de Bayes):
    P(x | z) = O(z | x)·P(x) / Σ_x' O(z | x')·P(x')
con O(z=1 | x=1) = 1 − p_fn  y  O(z=1 | x=0) = p_fp.

Entropía (variable I4):
    H(b_t) = Σ_celdas h(p),  h(p) = −p·log₂p − (1−p)·log₂(1−p)
"""
from __future__ import annotations

import numpy as np

from .world import BUILDING, ROAD, Observation, World

EPS = 1e-6


def binary_entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class Belief:
    """mode = 'bayes' (S3), 'naive' (S1: la última observación es la verdad) u 'oracle' (S2)."""

    def __init__(self, world: World, mode: str = "bayes", prior_block=None, prior_fire=0.02):
        cfg = world.cfg
        self.world = world
        self.mode = mode
        n = world.n
        self.is_road = world.cell == ROAD
        self.is_bld = world.cell == BUILDING
        pb0 = cfg.initial_block if prior_block is None else prior_block
        if mode == "naive":
            pb0, prior_fire = 0.0, 0.0                     # optimista: lo no visto está libre
        self.pb = np.where(self.is_road, pb0, 0.0)
        self.pf = np.where(self.is_bld, prior_fire, 0.0)
        self.burned = np.zeros((n, n), bool)
        self.t_obs = np.full((n, n), -1, int)             # último tick con información
        self.civs: dict[int, tuple] = {}                   # id -> (pos, hp, tick)
        self.closed: set[int] = set()                      # civiles rescatados / cargados / muertos confirmados
        self.presence: dict[int, float] = {}               # P(civil sigue atrapado ahí)
        self.gone: dict[int, int] = {}                     # descartados localmente: id -> tick
        # riesgo de bloqueo por tick (fracción esperada de calles afectadas por réplica)
        R = cfg.aftershock_radius
        area = min(1.0, (2 * R + 1) ** 2 / n ** 2)
        self.h_block = cfg.p_r * cfg.q_block * 0.5 * area
        self.p_fn, self.p_fp, self.p_f = cfg.p_fn, cfg.p_fp, cfg.p_f
        if mode == "oracle":
            self.sync_oracle()

    # ------------------------------------------------------------------ oráculo (S2)
    def sync_oracle(self):
        w = self.world
        self.pb = w.blocked.astype(float)
        self.pf = (w.fire > 0).astype(float)
        self.burned = w.burned.copy()
        self.t_obs[:] = w.tick
        self.civs = {c.id: (c.pos, c.hp, w.tick) for c in w.civilians if c.status == "trapped"}
        self.presence = {k: 1.0 for k in self.civs}

    # ------------------------------------------------------------------ predicción
    def predict(self):
        if self.mode != "bayes":
            for k, (pos, hp, t) in list(self.civs.items()):
                self.civs[k] = (pos, hp - self.world.cfg.delta, t)
            return
        self.pb = np.where(self.is_road, self.pb + (1 - self.pb) * self.h_block, 0.0)
        pf = self.pf
        pad = np.pad(pf, 1)
        mean8 = sum(np.roll(np.roll(pad, dr, 0), dc, 1)[1:-1, 1:-1]
                    for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)) / 8.0
        spread = np.clip(self.p_f * mean8, 0, 1)
        self.pf = np.where(self.is_bld & ~self.burned, 1 - (1 - pf) * (1 - spread), 0.0)
        delta = self.world.cfg.delta
        for k, (pos, hp, t) in list(self.civs.items()):
            self.civs[k] = (pos, hp - delta * (1 + 2 * self.pf[pos]), t)

    # ------------------------------------------------------------------ corrección
    def update(self, obs: Observation):
        rr, cc = obs.cells[:, 0], obs.cells[:, 1]
        self.t_obs[rr, cc] = obs.tick
        self.burned[rr, cc] |= obs.burned
        if self.mode == "bayes":
            self.pb[rr, cc] = self._bayes(self.pb[rr, cc], obs.z_block)
            self.pf[rr, cc] = self._bayes(self.pf[rr, cc], obs.z_fire)
        else:  # naive
            self.pb[rr, cc] = obs.z_block.astype(float)
            self.pf[rr, cc] = obs.z_fire.astype(float)
        self.pb[~self.is_road] = 0.0
        self.pf[~self.is_bld | self.burned] = 0.0
        seen = set()
        for cid, pos, hp in obs.civilians:
            seen.add(cid)
            if cid not in self.closed:
                self.civs[cid] = (pos, hp, obs.tick)
                self.presence[cid] = 0.99
                self.gone.pop(cid, None)
        # evidencia negativa
        r0, c0 = obs.cells.min(0)
        r1, c1 = obs.cells.max(0)
        for cid, (pos, hp, t) in list(self.civs.items()):
            if self.burned[pos]:                               # edificio destruido: nadie sobrevive
                self.close_civilian(cid)
            elif cid not in seen and r0 <= pos[0] <= r1 and c0 <= pos[1] <= c1:
                if self.mode == "naive":                       # S1: no lo veo => no está
                    self._drop(cid, obs.tick)
                    continue
                p = self.presence.get(cid, 0.99)               # Bayes con O(no detectado | presente) = p_fn
                p = p * self.p_fn / (p * self.p_fn + (1 - p))
                self.presence[cid] = p
                if p < 0.05:
                    self._drop(cid, obs.tick)

    def _bayes(self, prior, z):
        like1 = np.where(z, 1 - self.p_fn, self.p_fn)        # O(z | x = 1)
        like0 = np.where(z, self.p_fp, 1 - self.p_fp)        # O(z | x = 0)
        post = like1 * prior / (like1 * prior + like0 * (1 - prior) + EPS)
        return np.clip(post, 0.001, 0.999)

    # ------------------------------------------------------------------ hechos propios
    def set_clear(self, pos):
        self.pb[pos] = 0.0 if self.mode != "bayes" else 0.001
        self.t_obs[pos] = self.world.tick

    def close_civilian(self, cid):
        self.civs.pop(cid, None)
        self.presence.pop(cid, None)
        self.closed.add(cid)

    def _drop(self, cid, tick):
        self.civs.pop(cid, None)
        self.presence.pop(cid, None)
        self.gone[cid] = tick

    # ------------------------------------------------------------------ fusión (mensajes)
    def merge(self, other: "Belief"):
        """Adopta la información más reciente de otra creencia (fusión por recencia)."""
        newer = other.t_obs > self.t_obs
        self.pb[newer] = other.pb[newer]
        self.pf[newer] = other.pf[newer]
        self.t_obs[newer] = other.t_obs[newer]
        self.burned |= other.burned
        self.closed |= other.closed
        for cid in self.closed:
            self.civs.pop(cid, None)
        for cid, v in other.civs.items():
            if cid in self.closed or v[2] <= self.gone.get(cid, -1):
                continue
            if cid not in self.civs or v[2] > self.civs[cid][2]:
                self.civs[cid] = v
                self.presence[cid] = other.presence.get(cid, 0.99)

    def snapshot(self) -> "Belief":
        b = Belief.__new__(Belief)
        b.__dict__.update(self.__dict__)
        b.pb, b.pf, b.burned, b.t_obs = self.pb.copy(), self.pf.copy(), self.burned.copy(), self.t_obs.copy()
        b.civs, b.closed = dict(self.civs), set(self.closed)
        b.presence, b.gone = dict(self.presence), dict(self.gone)
        return b

    # ------------------------------------------------------------------ medidas
    def entropy(self) -> float:
        """H(b_t) en bits (calles + edificios no destruidos)."""
        h = binary_entropy(self.pb)[self.is_road].sum()
        h += binary_entropy(self.pf)[self.is_bld & ~self.burned].sum()
        return float(h)

    def entropy_map(self) -> np.ndarray:
        h = np.where(self.is_road, binary_entropy(self.pb), 0.0)
        h += np.where(self.is_bld & ~self.burned, binary_entropy(self.pf), 0.0)
        return h

    def blocked_mask(self, thr=0.5):
        return self.pb > thr
