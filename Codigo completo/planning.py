"""Planificación deliberativa: MDP de navegación resuelto con Value Iteration
o Policy Iteration.

MDP ⟨S, A, T, R, γ⟩ por agente
* S: celdas transitables de la grilla.
* A: {N, S, E, O, QUEDARSE}.
* T: el movimiento hacia la celda j tiene éxito con prob.
      (1 − slip)·(1 − pb[j]); si falla, el agente se queda en i.
  ``pb`` viene de la creencia b_t: esto es la aproximación QMDP
  (se planifica sobre el MDP subyacente ponderado por la creencia).
* R: recompensa R[j] al llegar a una celda objetivo (absorbente) y un costo
  por paso c < 0.
* γ: factor de descuento (variable I5).

Ecuación de Bellman:
    Q(i, a) = c + p_ij·(R[j] + γ·V[j]·[j no terminal]) + (1 − p_ij)·γ·V[i]
    V(i)    = max_a Q(i, a)
"""
from __future__ import annotations

from collections import deque

import numpy as np

ACTIONS = [(-1, 0), (1, 0), (0, 1), (0, -1), (0, 0)]   # N, S, E, O, quedarse
STEP_COST = -0.02


class GridMDP:
    def __init__(self, passable: np.ndarray):
        self.n = passable.shape[0]
        self.cells = [tuple(p) for p in np.argwhere(passable)]
        self.index = -np.ones(passable.shape, int)
        for k, (r, c) in enumerate(self.cells):
            self.index[r, c] = k
        S = len(self.cells)
        self.S = S
        nbr = np.zeros((S, len(ACTIONS)), int)
        for k, (r, c) in enumerate(self.cells):
            for a, (dr, dc) in enumerate(ACTIONS):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.n and 0 <= cc < self.n and self.index[rr, cc] >= 0:
                    nbr[k, a] = self.index[rr, cc]
                else:
                    nbr[k, a] = k
        self.nbr = nbr
        self.rc = np.array(self.cells)

    # ------------------------------------------------------------------ modelo
    def _model(self, pb_grid, reward_grid, slip):
        pb = pb_grid[self.rc[:, 0], self.rc[:, 1]]
        R = reward_grid[self.rc[:, 0], self.rc[:, 1]]
        term = R > 0
        p = (1 - slip) * (1 - pb[self.nbr])            # (S, A) prob. de éxito
        moving = self.nbr != np.arange(self.S)[:, None]
        p = np.where(moving, p, 0.0)
        return p, R, term

    def _q(self, V, p, R, term, gamma):
        Vn = V[self.nbr]
        gain = R[self.nbr] + gamma * np.where(term[self.nbr], 0.0, Vn)
        return STEP_COST + p * gain + (1 - p) * gamma * V[:, None]

    # ------------------------------------------------------------------ Value Iteration
    def value_iteration(self, pb_grid, reward_grid, gamma, slip=0.05, eps=1e-3, V0=None, max_iter=3000):
        p, R, term = self._model(pb_grid, reward_grid, slip)
        V = np.zeros(self.S) if V0 is None else V0.copy()
        it = 0
        for it in range(1, max_iter + 1):
            Q = self._q(V, p, R, term, gamma)
            Vn = Q.max(1)
            Vn[term] = 0.0
            diff = np.abs(Vn - V).max()
            V = Vn
            if diff < eps * (1 - gamma) / max(gamma, 1e-9):   # cota ||V − V*|| < eps
                break
        Q = self._q(V, p, R, term, gamma)
        return V, Q, it

    # ------------------------------------------------------------------ Policy Iteration
    def policy_iteration(self, pb_grid, reward_grid, gamma, slip=0.05, V0=None, max_iter=100, **_):
        p, R, term = self._model(pb_grid, reward_grid, slip)
        S = self.S
        V = np.zeros(S) if V0 is None else V0.copy()
        pi = self._q(V, p, R, term, gamma).argmax(1)
        rows = np.arange(S)
        it = 0
        for it in range(1, max_iter + 1):
            # evaluación exacta: (I − γ P_π) V = r_π
            j = self.nbr[rows, pi]
            pj = p[rows, pi]
            P = np.zeros((S, S))
            r = STEP_COST + pj * R[j]
            np.add.at(P, (rows, j), pj * np.where(term[j], 0.0, 1.0))
            P[rows, rows] += 1 - pj
            P[term] = 0.0
            r[term] = 0.0
            V = np.linalg.solve(np.eye(S) - gamma * P, r)
            Qn = self._q(V, p, R, term, gamma)
            new_pi = Qn.argmax(1)
            keep = Qn[rows, pi] >= Qn[rows, new_pi] - 1e-9     # evita ciclos por empates
            new_pi = np.where(keep, pi, new_pi)
            if np.array_equal(new_pi, pi):
                break
            pi = new_pi
        return V, self._q(V, p, R, term, gamma), it

    def solve(self, method, *a, **kw):
        return (self.policy_iteration if method == "pi" else self.value_iteration)(*a, **kw)

    def ranked_actions(self, Q, pos):
        k = self.index[pos]
        return list(np.argsort(-Q[k])), Q[k]


def bfs_distances(passable: np.ndarray, sources) -> np.ndarray:
    """Distancias en pasos desde un conjunto de celdas (inf si inalcanzable)."""
    n = passable.shape[0]
    dist = np.full((n, n), np.inf)
    q = deque()
    for s in sources:
        if passable[s]:
            dist[s] = 0
            q.append(s)
    while q:
        r, c = q.popleft()
        for dr, dc in ACTIONS[:4]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n and passable[rr, cc] and dist[rr, cc] == np.inf:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    return dist


def bfs_next_step(passable: np.ndarray, start, goals):
    """Primer paso del camino más corto hacia el objetivo más cercano (para S1)."""
    goals = [g for g in goals if passable[g]]
    if not goals:
        return None, np.inf
    dist = bfs_distances(passable, goals)
    if dist[start] == np.inf:
        return None, np.inf
    if dist[start] == 0:
        return (0, 0), 0
    best, bd = None, dist[start]
    for dr, dc in ACTIONS[:4]:
        rr, cc = start[0] + dr, start[1] + dc
        if 0 <= rr < dist.shape[0] and 0 <= cc < dist.shape[1] and dist[rr, cc] < bd:
            best, bd = (dr, dc), dist[rr, cc]
    return best, dist[start]
