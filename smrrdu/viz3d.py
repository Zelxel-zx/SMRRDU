"""Demostración 3D en tiempo real (PyGame + NumPy) del sistema SMRRDU.

Usa el mismo simulador que los experimentos (smrrdu.sim.Simulation): lo que se ve
es exactamente lo que miden las métricas. La escena se dibuja con un motor 3D de
proyección en perspectiva propio (sin OpenGL), igual que las prácticas de clase.

Qué se ve
  - Ciudad 20 × 20: calles, edificios (altura variable), refugio, depósitos y bases.
  - Calles bloqueadas con escombros, edificios en llamas y edificios colapsados.
  - Civiles atrapados: marcador sobre el edificio, de verde (sano) a rojo (crítico).
  - Brigadas: ambulancias, bomberos y unidades de escombros; torres de los coordinadores.
  - Mensajes FIPA-ACL como rayos entre agentes (color por performativa); los perdidos
    se cortan a mitad de camino con una X roja.
  - [V] Vista de CREENCIA: la ciudad como la imagina el agente seleccionado; lo que
    nunca ha visto queda bajo niebla.

Controles
  Arrastrar ratón / flechas: orbitar · rueda: zoom · [Espacio] pausa · [+/-] velocidad
  [S] avanzar un tick (en pausa) · [N]/[P] agente siguiente/anterior · [F] seguir al agente
  [V] realidad / creencia · [K] radio del sensor · [I] mostrar también los INFORM · [L] leyenda
  [1] [2] [3] reiniciar con S1 / S2 / S3 (misma semilla) · [R] reiniciar · [Esc] salir
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import pygame

from .config import Config
from .sim import Simulation
from .world import BASE, BUILDING, DEPOT, REFUGE, ROAD

# ------------------------------------------------------------------ paleta
BG_TOP = np.array([14, 20, 34])
BG_BOT = np.array([30, 44, 70])
C_ROAD = np.array([58, 62, 72])
C_LOT = np.array([40, 46, 56])
C_BLD = np.array([118, 128, 146])
C_BLD_TOP = np.array([150, 160, 176])
C_BURNED = np.array([34, 30, 30])
C_FIRE = np.array([255, 110, 20])
C_DEBRIS = np.array([125, 86, 46])
C_REFUGE = np.array([60, 170, 90])
C_DEPOT = np.array([60, 120, 210])
C_BASE = np.array([150, 100, 200])
C_FOG = np.array([62, 92, 150])
PANEL_W = 410

ROLE_NAME = {"ambulance": "Amb", "firefighter": "Bomb", "debris": "Esc"}
ROLE_ES = {"ambulance": "ambulancia", "firefighter": "bombero", "debris": "escombros"}
ROLE_BODY = {"ambulance": (235, 238, 242), "firefighter": (205, 45, 40), "debris": (235, 180, 40)}
ROLE_TRIM = {"ambulance": (215, 40, 40), "firefighter": (240, 240, 240), "debris": (60, 60, 60)}
MODE_ES = {"task": "tarea", "free": "explorando", "unload": "al refugio", "refill": "recarga agua",
           "refuel": "combustible", "idle": "espera"}
TASK_ES = {"rescue": "rescatar", "fire": "apagar", "clear": "despejar"}
PERF_COLOR = {"cfp": (250, 210, 70), "propose": (90, 200, 255), "accept-proposal": (90, 230, 120),
              "reject-proposal": (240, 110, 90), "refuse": (200, 120, 120), "failure": (255, 80, 80),
              "inform": (150, 170, 200)}
POLICY_ES = {"S1": "S1 reactiva", "S2": "S2 MDP centralizado (oráculo)", "S3": "S3 híbrida POMDP + Contract-Net"}


# ------------------------------------------------------------------ cámara
class Camera:
    def __init__(self, n: int):
        self.yaw, self.pitch, self.distance = 0.62, 0.98, 31.0
        self.target = np.zeros(3)
        self.desired_target = np.zeros(3)
        self.desired_distance = self.distance
        self.home_distance = self.distance
        self.fov = 50.0
        self.shake = 0.0

    def update(self, dt):
        a = min(1.0, dt * 5.0)
        self.target += (self.desired_target - self.target) * a
        self.distance += (self.desired_distance - self.distance) * a
        self.shake = max(0.0, self.shake - dt)

    def basis(self):
        cp, sp, cy, sy = math.cos(self.pitch), math.sin(self.pitch), math.cos(self.yaw), math.sin(self.yaw)
        tgt = self.target.copy()
        if self.shake > 0:
            tgt += np.random.normal(0, 0.18 * self.shake, 3)
        eye = tgt + self.distance * np.array([cp * sy, sp, cp * cy])
        fwd = tgt - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return eye, right, up, fwd


# ------------------------------------------------------------------ geometría
_BOX_FACES = np.array([(4, 5, 6, 7), (0, 3, 2, 1), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)])
_BOX_NORMALS = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0]], float)


def box(cx, cz, w, d, y0, y1, yaw=0.0):
    """Caja como 6 caras: devuelve (quads (6,4,3), normales (6,3)). Ejes: x columna, y altura, z fila."""
    hx, hz = w / 2, d / 2
    v = np.array([[-hx, y0, -hz], [hx, y0, -hz], [hx, y1, -hz], [-hx, y1, -hz],
                  [-hx, y0, hz], [hx, y0, hz], [hx, y1, hz], [-hx, y1, hz]], float)
    n = _BOX_NORMALS[[0, 1, 2, 3, 4, 5]]
    n = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0]], float)
    if yaw:
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        v, n = v @ R.T, n @ R.T
    v += [cx, 0, cz]
    return v[_BOX_FACES], n


@dataclass
class Ray:
    a: tuple
    b: tuple
    color: tuple
    born: float
    lost: bool
    life: float = 0.9


@dataclass
class Fx:
    pos: tuple
    kind: str
    born: float
    life: float = 1.2
    text: str = ""
    color: tuple = (255, 255, 255)


# ------------------------------------------------------------------ escena
class Scene3D:
    def __init__(self, cfg: Config):
        self.base_cfg = cfg
        self.camera = None
        self.reset(cfg)

    # -------------------------------------------------- estado de la simulación
    def reset(self, cfg: Config):
        self.cfg = cfg.with_(log_msgs=True)
        self.sim = Simulation(self.cfg)
        self.w = self.sim.world
        n = self.w.n
        self.off = (n - 1) / 2.0
        if self.camera is None:
            self.camera = Camera(n)
        rng = np.random.default_rng(7)
        self.height = np.where(self.w.cell == BUILDING, rng.uniform(0.45, 1.35, (n, n)), 0.0)
        self.prev_pos = {a.id: a.pos for a in self.sim.agents}
        self.msg_i = 0
        self.ev_i = 0
        self.rays: list[Ray] = []
        self.fx: list[Fx] = []
        self.console: list[tuple] = []
        self.sel = 0
        self.H_hist: list[float] = []
        self.flash = None
        self._build_static()

    def _xz(self, pos):
        return pos[1] - self.off, pos[0] - self.off

    def _build_static(self):
        w = self.w
        n = w.n
        quads, norms, kinds, cells = [], [], [], []
        up = np.array([0.0, 1.0, 0.0])
        for r in range(n):
            for c in range(n):
                x, z = self._xz((r, c))
                q = np.array([[x - .5, 0, z - .5], [x + .5, 0, z - .5], [x + .5, 0, z + .5], [x - .5, 0, z + .5]])
                quads.append(q); norms.append(up); kinds.append(0); cells.append((r, c))
        self.g_quads = np.array(quads)
        self.g_norms = np.array(norms)
        self.g_cells = np.array(cells)
        # edificios: caja completa y versión colapsada
        self.b_cells = [tuple(p) for p in w.buildings]
        bq, bn, bk, bc = [], [], [], []
        for (r, c) in self.b_cells:
            x, z = self._xz((r, c))
            q, nn = box(x, z, 0.86, 0.86, 0.0, self.height[r, c])
            bq.append(q); bn.append(nn); bc.append((r, c))
        self.b_quads, self.b_norms = np.array(bq), np.array(bn)            # (B,6,4,3)
        rq, rn = [], []
        rng = np.random.default_rng(3)
        for (r, c) in self.b_cells:
            x, z = self._xz((r, c))
            q, nn = box(x + rng.uniform(-.08, .08), z + rng.uniform(-.08, .08), 0.8, 0.7, 0.0, 0.22, yaw=rng.uniform(0, .5))
            rq.append(q); rn.append(nn)
        self.r_quads, self.r_norms = np.array(rq), np.array(rn)
        # escombros en calles (uno por celda de calle)
        self.road_cells = [tuple(p) for p in np.argwhere(w.cell == ROAD)]
        dq, dn = [], []
        for (r, c) in self.road_cells:
            x, z = self._xz((r, c))
            q1, n1 = box(x - .12, z + .05, 0.5, 0.42, 0, 0.26, yaw=0.5)
            q2, n2 = box(x + .15, z - .1, 0.36, 0.3, 0, 0.18, yaw=-0.3)
            dq.append(np.concatenate([q1, q2])); dn.append(np.concatenate([n1, n2]))
        self.d_quads, self.d_norms = np.array(dq), np.array(dn)

    def step(self):
        self.prev_pos = {a.id: a.pos for a in self.sim.agents}
        self.sim.step()
        a = self.sim.agents[self.sel]
        self.H_hist.append(a.belief.entropy())

    def interp(self, ag, alpha):
        pa = self.prev_pos.get(ag.id, ag.pos)
        return (pa[0] + (ag.pos[0] - pa[0]) * alpha, pa[1] + (ag.pos[1] - pa[1]) * alpha)

    def name(self, aid):
        if aid in self.sim.by_id:
            ag = self.sim.by_id[aid]
            return f"{ROLE_NAME[ag.role]}_{aid}"
        for c in self.sim.coordinators:
            if c.id == aid:
                return f"Coord_S{c.sector}"
        return str(aid)

    def pos_of(self, aid):
        if aid in self.sim.by_id:
            return self.sim.by_id[aid].pos
        for c in self.sim.coordinators:
            if c.id == aid:
                return c.pos
        return None

    def harvest(self, now, show_inform):
        """Pasa los mensajes y eventos nuevos del simulador a rayos, consola y efectos."""
        log = self.sim.bus.log
        new = log[self.msg_i:]
        self.msg_i = len(log)
        for m in new:
            perf = m["performative"]
            is_cnet = perf != "inform" or m["content"].startswith(("commit", "done"))
            if is_cnet:
                self.console.append((m["tick"], self.name(m["sender"]), self.name(m["receiver"]), perf,
                                     m["content"], m["delivered"]))
            if is_cnet or show_inform:
                pa, pb = self.pos_of(m["sender"]), self.pos_of(m["receiver"])
                if pa is not None and pb is not None and pa != pb:
                    self.rays.append(Ray(pa, pb, PERF_COLOR.get(perf, (200, 200, 200)), now, not m["delivered"]))
        self.console = self.console[-60:]
        if len(self.rays) > 140:
            self.rays = self.rays[-140:]
        evs = self.w.events[self.ev_i:]
        self.ev_i = len(self.w.events)
        for (t, kind, pos) in evs:
            if kind == "réplica":
                self.camera.shake = 1.0
                self.fx.append(Fx(pos, "ring", now, 2.0))
                self.flash = (now, f"¡RÉPLICA! epicentro en ({pos[0]}, {pos[1]})")
            elif kind == "colapso":
                self.fx.append(Fx(pos, "dust", now, 1.6))
                self.fx.append(Fx(pos, "text", now, 1.6, "colapso", (255, 140, 90)))


# ------------------------------------------------------------------ render
class Renderer:
    def __init__(self):
        self.font_s = pygame.font.SysFont("consolas", 12)
        self.font_sb = pygame.font.SysFont("consolas", 12, bold=True)
        self.font_m = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_t = pygame.font.SysFont("consolas", 17, bold=True)
        self.font_big = pygame.font.SysFont("consolas", 26, bold=True)
        self.light = np.array([0.45, 0.85, 0.30])
        self.light /= np.linalg.norm(self.light)
        self._bg = None

    # -------------------------------------------------- proyección
    def setup(self, cam: Camera, W, H):
        self.eye, self.right, self.up, self.fwd = cam.basis()
        self.W, self.H = W, H
        self.focal = (0.5 * (W - PANEL_W)) / math.tan(math.radians(cam.fov * 0.5))

    def proj(self, pts):
        rel = pts - self.eye
        xc, yc, zc = rel @ self.right, rel @ self.up, rel @ self.fwd
        z = np.maximum(zc, 0.3)
        cx = (self.W - PANEL_W - 12) / 2
        return np.stack([cx + xc * self.focal / z, self.H / 2 + 10 - yc * self.focal / z], -1), zc

    def p1(self, p):
        s, z = self.proj(np.array([p], float))
        return (float(s[0, 0]), float(s[0, 1])), float(z[0])

    def shade(self, color, normals):
        k = 0.42 + 0.58 * np.clip(normals @ self.light, 0, 1)
        return np.clip(np.asarray(color, float) * k[..., None], 0, 255)

    def queue(self, dl, quads, normals, colors, cull=True):
        """Añade caras (N,4,3) a la lista de dibujo con su color sombreado."""
        if len(quads) == 0:
            return
        ctr = quads.mean(1)
        if cull:
            vis = np.einsum("ij,ij->i", normals, self.eye - ctr) > 0
            quads, normals, colors, ctr = quads[vis], normals[vis], colors[vis], ctr[vis]
            if len(quads) == 0:
                return
        scr, z = self.proj(quads.reshape(-1, 3))
        scr, z = scr.reshape(-1, 4, 2), z.reshape(-1, 4)
        keep = z.min(1) > 0.3
        col = self.shade(colors, normals)
        depth = (ctr - self.eye) @ self.fwd
        for i in np.nonzero(keep)[0]:
            dl.append((depth[i], 0, scr[i], tuple(int(v) for v in col[i])))

    def background(self, surf):
        W, H = surf.get_size()
        if self._bg is None or self._bg.get_size() != (W, H):
            self._bg = pygame.Surface((W, H))
            for y in range(H):
                t = y / max(1, H - 1)
                pygame.draw.line(self._bg, tuple(int(v) for v in BG_TOP * (1 - t) + BG_BOT * t), (0, y), (W, y))
        surf.blit(self._bg, (0, 0))

    # -------------------------------------------------- escena
    def draw(self, surf, sc: Scene3D, now, alpha, opts):
        W, H = surf.get_size()
        self.setup(sc.camera, W, H)
        self.background(surf)
        w, sim = sc.w, sc.sim
        agent = sim.agents[sc.sel]
        belief_view = opts["belief"]
        b = agent.belief
        seen = b.t_obs >= 0 if belief_view else np.ones((w.n, w.n), bool)
        fog = ~seen
        flick = 0.85 + 0.15 * math.sin(now * 13.0)

        # ---------- suelo
        cells = sc.g_cells
        ct = w.cell[cells[:, 0], cells[:, 1]]
        col = np.where((ct == ROAD)[:, None], C_ROAD, C_LOT).astype(float)
        col[ct == REFUGE] = C_REFUGE
        col[ct == DEPOT] = C_DEPOT
        col[ct == BASE] = C_BASE
        if belief_view:
            pb = b.pb[cells[:, 0], cells[:, 1]]
            roadm = ct == ROAD
            col[roadm] = col[roadm] * (1 - 0.6 * pb[roadm, None]) + C_DEBRIS * 0.6 * pb[roadm, None]
            f = fog[cells[:, 0], cells[:, 1]]
            col[f] = col[f] * 0.25 + C_FOG * 0.75
        ground = []
        self.queue(ground, sc.g_quads, sc.g_norms, col, cull=False)
        ground.sort(key=lambda t: -t[0])
        for d, _, pts, c in ground:
            pygame.draw.polygon(surf, c, pts)
            pygame.draw.polygon(surf, (28, 32, 40), pts, 1)

        # ---------- elementos sobre el suelo (líneas de sector, radio del sensor, anillos)
        self._ground_overlays(surf, sc, agent, now, opts, alpha)

        dl = []
        # ---------- edificios
        bi = np.array(sc.b_cells)
        if belief_view:
            fire = np.where(b.pf[bi[:, 0], bi[:, 1]] > 0.5, np.maximum(b.pf[bi[:, 0], bi[:, 1]], 0.3), 0.0)
            burned = b.burned[bi[:, 0], bi[:, 1]]
            fogb = fog[bi[:, 0], bi[:, 1]]
        else:
            fire = w.fire[bi[:, 0], bi[:, 1]]
            burned = w.burned[bi[:, 0], bi[:, 1]]
            fogb = np.zeros(len(bi), bool)
        standing = ~burned
        base = np.tile(C_BLD, (len(bi), 6, 1)).astype(float)
        base[:, 3] = C_BLD_TOP
        on = fire > 0
        mix = (0.35 + 0.65 * fire[on])[:, None, None] * flick
        base[on] = base[on] * (1 - mix) + C_FIRE * mix
        show = standing & ~fogb
        self.queue(dl, sc.b_quads[show].reshape(-1, 4, 3), sc.b_norms[show].reshape(-1, 3),
                   base[show].reshape(-1, 3))
        if fogb.any():
            fc = np.tile(C_FOG * (0.85 + 0.15 * math.sin(now * 2)), (int(fogb.sum()) * 6, 1))
            self.queue(dl, sc.r_quads[fogb].reshape(-1, 4, 3), sc.r_norms[fogb].reshape(-1, 3), fc)
        burned = burned & ~fogb
        rc = np.tile(C_BURNED, (int(burned.sum()) * 6, 1)).astype(float)
        self.queue(dl, sc.r_quads[burned].reshape(-1, 4, 3), sc.r_norms[burned].reshape(-1, 3), rc)
        # llamas y humo
        for k in np.nonzero(on & show)[0]:
            r, c = bi[k]
            x, z = sc._xz((r, c))
            hgt = sc.height[r, c]
            for j in range(3):
                ph = now * 2.2 + j * 2.1 + r * 0.7 + c * 0.3
                yy = hgt + 0.15 + (ph % 1.0) * 0.9
                p, d = self.p1((x + 0.18 * math.sin(ph * 3), yy, z + 0.18 * math.cos(ph * 2)))
                rad = max(2, int((1 - ph % 1.0) * 120 * (0.4 + fire[k]) / max(d, 1)))
                dl.append((d - 0.01, 1, p, ((255, 200 - 90 * (j % 2), 40), rad)))
            ps, d = self.p1((x, hgt + 1.3 + (now * 0.5 % 1.0), z))
            dl.append((d, 1, ps, ((90, 90, 100), max(2, int(160 / max(d, 1))))))

        # ---------- escombros en calles
        rcell = np.array(sc.road_cells)
        blk = (b.pb[rcell[:, 0], rcell[:, 1]] > 0.5) if belief_view else w.blocked[rcell[:, 0], rcell[:, 1]]
        if belief_view:
            blk &= ~fog[rcell[:, 0], rcell[:, 1]]
        if blk.any():
            dc = np.tile(C_DEBRIS, (int(blk.sum()) * 12, 1)).astype(float)
            self.queue(dl, sc.d_quads[blk].reshape(-1, 4, 3), sc.d_norms[blk].reshape(-1, 3), dc)

        # ---------- refugio, depósitos y bases
        for (r, c) in w.refuges:
            x, z = sc._xz((r, c))
            q, n = box(x, z, 0.12, 0.12, 0, 2.2); self.queue(dl, q, n, np.tile((230, 230, 230), (6, 1)))
            q, n = box(x, z + 0.0, 0.62, 0.1, 1.75, 2.3); self.queue(dl, q, n, np.tile((240, 240, 240), (6, 1)))
            q, n = box(x, z + 0.06, 0.4, 0.06, 1.95, 2.1); self.queue(dl, q, n, np.tile((40, 170, 80), (6, 1)))
            q, n = box(x, z + 0.06, 0.14, 0.06, 1.8, 2.25); self.queue(dl, q, n, np.tile((40, 170, 80), (6, 1)))
        for (r, c) in w.depots:
            x, z = sc._xz((r, c))
            q, n = box(x, z, 0.55, 0.55, 0, 0.75); self.queue(dl, q, n, np.tile((70, 130, 215), (6, 1)))
        for (r, c) in w.bases:
            x, z = sc._xz((r, c))
            q, n = box(x, z, 0.7, 0.7, 0, 0.35); self.queue(dl, q, n, np.tile((150, 100, 200), (6, 1)))

        # ---------- civiles atrapados
        if belief_view:
            civs = [(pos, hp, b.presence.get(k, 0.99)) for k, (pos, hp, t) in b.civs.items()]
        else:
            civs = [(cv.pos, cv.hp, 1.0) for cv in w.civilians if cv.status == "trapped"]
        for pos, hp, pr in civs:
            if belief_view and fog[pos]:
                continue
            x, z = sc._xz(pos)
            hgt = sc.height[pos] if not w.burned[pos] else 0.25
            bob = 0.08 * math.sin(now * 4 + pos[0] + pos[1])
            p, d = self.p1((x, hgt + 0.55 + bob, z))
            p0, _ = self.p1((x, hgt + 0.05, z))
            t = max(0.0, min(1.0, hp / 100))
            cc = (int(255 * (1 - t)), int(60 + 180 * t), 60)
            rad = max(3, int(150 / max(d, 1)))
            dl.append((d - 0.02, 2, (p0, p, cc, rad, pr), None))

        # ---------- coordinadores (torres de antena)
        for co in sim.coordinators:
            x, z = sc._xz(co.pos)
            q, n = box(x, z, 0.14, 0.14, 0, 1.6); self.queue(dl, q, n, np.tile((60, 180, 110), (6, 1)))
            q, n = box(x, z, 0.36, 0.36, 1.55, 1.75); self.queue(dl, q, n, np.tile((80, 220, 140), (6, 1)))
            p, d = self.p1((x, 2.0, z))
            dl.append((d - 0.05, 3, p, (f"Coord_S{co.sector}", (120, 235, 160))))

        # ---------- brigadas
        for ag in sim.agents:
            pa = sc.prev_pos.get(ag.id, ag.pos)
            x, z = sc._xz(sc.interp(ag, alpha))
            dr, dcol = ag.pos[0] - pa[0], ag.pos[1] - pa[1]
            if dr or dcol:
                ag._yaw = math.atan2(dcol, dr)
            yaw = getattr(ag, "_yaw", 0.0)
            body = ROLE_BODY[ag.role]
            q, n = box(x, z, 0.34, 0.6, 0.06, 0.38, yaw=yaw); self.queue(dl, q, n, np.tile(body, (6, 1)))
            q, n = box(x + 0.16 * math.sin(yaw), z + 0.16 * math.cos(yaw), 0.3, 0.22, 0.38, 0.58, yaw=yaw)
            self.queue(dl, q, n, np.tile(ROLE_TRIM[ag.role], (6, 1)))
            if ag.role == "ambulance":
                lc = (255, 40, 40) if int(now * 4) % 2 else (60, 120, 255)
                q, n = box(x - 0.1 * math.sin(yaw), z - 0.1 * math.cos(yaw), 0.14, 0.1, 0.38, 0.48, yaw=yaw)
                self.queue(dl, q, n, np.tile(lc, (6, 1)))
            p, d = self.p1((x, 0.95, z))
            sel = ag.id == agent.id
            txt = f"{ROLE_NAME[ag.role]}_{ag.id}"
            if opts.get("labels_mode") and ag.task:
                txt += f" [{TASK_ES.get(ag.task[0], ag.task[0])}]"
            dl.append((d - 0.05, 3, p, (txt, (255, 235, 120) if sel else (225, 230, 240))))
            # acción en curso
            act = ag.last_action
            if act and act[0] == "extinguish":
                tx, tz = sc._xz(act[1])
                self._spray(dl, (x, 0.5, z), (tx, sc.height[act[1]] * 0.8, tz), now, (120, 190, 255))
            elif act and act[0] == "clear":
                tx, tz = sc._xz(act[1])
                self._spray(dl, (x, 0.4, z), (tx, 0.2, tz), now, (255, 210, 80))
            elif act and act[0] == "rescue":
                cv = w.civilians[act[1]]
                tx, tz = sc._xz(cv.pos)
                self._spray(dl, (x, 0.5, z), (tx, sc.height[cv.pos] * 0.6, tz), now, (255, 255, 255))

        # ---------- mensajes FIPA-ACL
        for ray in sc.rays:
            t = (now - ray.born) / ray.life
            if t > 1.0:
                continue
            ax, az = sc._xz(ray.a)
            bx, bz = sc._xz(ray.b)
            n_seg = 10
            stop = 0.5 if ray.lost else 1.0
            pts = []
            for i in range(n_seg + 1):
                u = stop * i / n_seg
                pts.append((ax + (bx - ax) * u, 1.0 + 1.6 * math.sin(math.pi * u), az + (bz - az) * u))
            scr, zz = self.proj(np.array(pts))
            dmean = float(zz.mean())
            head = min(t * 1.6, 1.0)
            dl.append((dmean - 0.1, 4, scr, (ray.color, head, ray.lost, 1 - t)))
        sc.rays = [r for r in sc.rays if now - r.born < r.life]

        # ---------- efectos
        for fx in sc.fx:
            t = (now - fx.born) / fx.life
            if t > 1:
                continue
            x, z = sc._xz(fx.pos)
            if fx.kind == "ring":
                k = 40
                rr = 0.5 + 5.5 * t
                ring = np.array([(x + rr * math.cos(2 * math.pi * i / k), 0.05, z + rr * math.sin(2 * math.pi * i / k)) for i in range(k)])
                scr, zz = self.proj(ring)
                dl.append((float(zz.max()) + 50, 5, scr, ((255, 80, 60), 1 - t)))
            elif fx.kind == "dust":
                p, d = self.p1((x, 0.4 + 1.2 * t, z))
                dl.append((d, 1, p, ((140, 120, 100), max(2, int((1 + 3 * t) * 90 / max(d, 1))))))
            elif fx.kind == "text":
                p, d = self.p1((x, 1.6 + 1.0 * t, z))
                dl.append((d - 0.2, 3, p, (fx.text, fx.color)))
        sc.fx = [f for f in sc.fx if (now - f.born) < f.life]

        # ---------- pintar de atrás hacia adelante
        dl.sort(key=lambda t: -t[0])
        for d, kind, a, bb in dl:
            if kind == 0:
                pygame.draw.polygon(surf, bb, a)
                pygame.draw.polygon(surf, (20, 22, 30), a, 1)
            elif kind == 1:
                color, rad = bb
                pygame.draw.circle(surf, color, (int(a[0]), int(a[1])), rad)
            elif kind == 2:
                p0, p, cc, rad, pr = a
                pygame.draw.line(surf, (230, 230, 230), p0, p, 2)
                s = pygame.Surface((rad * 4, rad * 4), pygame.SRCALPHA)
                pulse = int(rad * (1.4 + 0.4 * math.sin(now * 6)))
                pygame.draw.circle(s, (*cc, int(70 * pr)), (rad * 2, rad * 2), min(pulse, rad * 2))
                pygame.draw.circle(s, (*cc, int(90 + 165 * pr)), (rad * 2, rad * 2), rad)
                pygame.draw.circle(s, (255, 255, 255, int(200 * pr)), (rad * 2, rad * 2), rad, 1)
                surf.blit(s, (p[0] - rad * 2, p[1] - rad * 2))
            elif kind == 3:
                text, color = bb
                img = self.font_sb.render(text, True, color)
                bgr = pygame.Surface((img.get_width() + 6, img.get_height() + 2), pygame.SRCALPHA)
                bgr.fill((10, 14, 22, 170))
                surf.blit(bgr, (a[0] - img.get_width() / 2 - 3, a[1] - img.get_height() - 1))
                surf.blit(img, (a[0] - img.get_width() / 2, a[1] - img.get_height()))
            elif kind == 4:
                color, head, lost, fade = bb
                pts = [tuple(p) for p in a]
                k = max(2, int(len(pts) * head))
                pygame.draw.lines(surf, color, False, pts[:k], 2)
                hx, hy = pts[k - 1]
                pygame.draw.circle(surf, (255, 255, 255), (int(hx), int(hy)), 4)
                pygame.draw.circle(surf, color, (int(hx), int(hy)), 3)
                if lost and head >= 1.0:
                    pygame.draw.line(surf, (255, 60, 60), (hx - 7, hy - 7), (hx + 7, hy + 7), 3)
                    pygame.draw.line(surf, (255, 60, 60), (hx - 7, hy + 7), (hx + 7, hy - 7), 3)
            elif kind == 5:
                color, fade = bb
                pygame.draw.lines(surf, tuple(int(v * fade + 30 * (1 - fade)) for v in color), True, [tuple(p) for p in a], 3)

    def _spray(self, dl, a, b, now, color):
        for i in range(4):
            u = ((now * 2.5) + i / 4) % 1.0
            p = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u + 0.3 * math.sin(math.pi * u), a[2] + (b[2] - a[2]) * u)
            s, d = self.p1(p)
            dl.append((d - 0.01, 1, s, (color, max(2, int(60 / max(d, 1))))))

    def _ground_overlays(self, surf, sc, agent, now, opts, alpha=1.0):
        w = sc.w
        n = w.n
        if sc.sim.coordinators:
            h = (n - 1) / 2.0
            for line in ([(0.0, -h - .5), (0.0, h + .5)], [(-h - .5, 0.0), (h + .5, 0.0)]):
                pts = np.array([(x, 0.02, z) for x, z in np.linspace(line[0], line[1], 30)])
                scr, _ = self.proj(pts)
                for i in range(0, len(scr) - 1, 2):
                    pygame.draw.line(surf, (70, 200, 120), scr[i], scr[i + 1], 2)
        x, z = sc._xz(sc.interp(agent, alpha))
        if opts["sensor"]:
            R = w.cfg.sensor_radius + 0.5
            sq = np.array([(x - R, 0.03, z - R), (x + R, 0.03, z - R), (x + R, 0.03, z + R), (x - R, 0.03, z + R)])
            scr, _ = self.proj(sq)
            s = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            pygame.draw.polygon(s, (255, 230, 120, 40), scr)
            pygame.draw.polygon(s, (255, 230, 120, 200), scr, 2)
            surf.blit(s, (0, 0))
        k = 24
        rr = 0.55 + 0.08 * math.sin(now * 5)
        ring = np.array([(x + rr * math.cos(2 * math.pi * i / k), 0.04, z + rr * math.sin(2 * math.pi * i / k)) for i in range(k)])
        scr, _ = self.proj(ring)
        pygame.draw.lines(surf, (255, 230, 90), True, [tuple(p) for p in scr], 3)


# ------------------------------------------------------------------ HUD
class HUD:
    def __init__(self, r: Renderer):
        self.r = r

    def panel(self, surf, rect, alpha=215):
        s = pygame.Surface(rect.size, pygame.SRCALPHA)
        s.fill((12, 16, 26, alpha))
        pygame.draw.rect(s, (70, 105, 140, 220), s.get_rect(), 1, border_radius=8)
        surf.blit(s, rect.topleft)

    def text(self, surf, txt, pos, font=None, color=(210, 222, 236)):
        surf.blit((font or self.r.font_s).render(txt, True, color), pos)

    def draw(self, surf, sc: Scene3D, now, opts, speed, paused):
        W, H = surf.get_size()
        r = self.r
        sim, w = sc.sim, sc.w
        st = [c.status for c in w.civilians]
        # ---------- barra superior
        self.panel(surf, pygame.Rect(12, 10, W - 24, 58))
        self.text(surf, "SMRRDU · RESCATE URBANO TRAS UN SISMO · SISTEMA MULTIAGENTE POMDP", (24, 16), r.font_t, (245, 205, 85))
        sub = (f"Política: {POLICY_ES[sc.cfg.policy]}  |  semilla {sc.cfg.seed}  |  γ={sc.cfg.gamma}  p_fn={sc.cfg.p_fn}  "
               f"p_loss={sc.cfg.p_loss}  |  tick {w.tick}/{sc.cfg.horizon}  |  vel {speed:.1f} ticks/s"
               + ("  [PAUSA]" if paused else ""))
        self.text(surf, sub, (24, 42))
        counters = [("RESCATADOS", st.count("rescued"), (90, 230, 130)), ("MUERTOS", st.count("dead"), (255, 90, 90)),
                    ("ATRAPADOS", st.count("trapped"), (255, 170, 70)), ("INCENDIOS", int((w.fire > 0).sum()), (255, 120, 40))]
        x = W - 26
        for label, val, col in reversed(counters):
            img = r.font_m.render(f"{label}: {val}", True, col)
            x -= img.get_width()
            surf.blit(img, (x, 18))
            x -= 22
        ag0 = sim.agents[sc.sel]
        if opts["belief"]:
            badge = f"VISTA: CREENCIA de {ROLE_NAME[ag0.role]}_{ag0.id}  ·  lo azul es lo que nunca ha visto  ·  [V] volver a la realidad"
            bc = (255, 230, 120)
        else:
            badge = "VISTA: REALIDAD  ·  [V] ver lo que cree el agente seleccionado"
            bc = (150, 220, 255)
        img = r.font_m.render(badge, True, bc)
        bgs = pygame.Surface((img.get_width() + 20, img.get_height() + 10), pygame.SRCALPHA)
        bgs.fill((12, 16, 26, 200))
        surf.blit(bgs, (12, 76)); surf.blit(img, (22, 81))

        # ---------- panel derecho
        pw = 410
        px = W - pw - 12
        self.panel(surf, pygame.Rect(px, 78, pw, H - 78 - 56))
        ag = sim.agents[sc.sel]
        y = 88
        self.text(surf, "AGENTE SELECCIONADO  [N]/[P] cambiar", (px + 12, y), r.font_m, (150, 220, 255)); y += 22
        task = f"{TASK_ES.get(ag.task[0], ag.task[0])} {ag.task[1]}" if ag.task else "—"
        self.text(surf, f"{ROLE_NAME[ag.role]}_{ag.id} ({ROLE_ES[ag.role]})   modo: {MODE_ES.get(ag.mode, ag.mode)}",
                  (px + 12, y), r.font_sb, (255, 235, 120)); y += 17
        self.text(surf, f"tarea: {task}   carga: {len(ag.load)}/{sc.cfg.capacity}   agua: {ag.water:.0f}", (px + 12, y)); y += 17
        self._bar(surf, px + 12, y + 3, 150, ag.fuel / sc.cfg.fuel_max, (90, 200, 255), "combustible")
        H_now = ag.belief.entropy()
        self.text(surf, f"H(b_t) = {H_now:5.1f} bits", (px + 260, y), r.font_sb, (200, 160, 255)); y += 20
        self._spark(surf, pygame.Rect(px + 12, y, pw - 24, 44), sc.H_hist)
        y += 52
        self.text(surf, "CONSOLA FIPA-ACL · Contract-Net", (px + 12, y), r.font_m, (150, 220, 255)); y += 18
        leg = [("cfp", "CFP"), ("propose", "PROPOSE"), ("accept-proposal", "ACCEPT"), ("reject-proposal", "REJECT"), ("refuse", "REFUSE")]
        lx = px + 12
        for k, lab in leg:
            img = r.font_s.render(lab, True, PERF_COLOR[k])
            surf.blit(img, (lx, y)); lx += img.get_width() + 10
        y += 18
        lines = max(4, (H - 56 - y - 10) // 15)
        for (t, a, b, perf, content, ok) in sc.console[-lines:]:
            col = PERF_COLOR.get(perf, (200, 200, 200)) if ok else (255, 90, 90)
            short = {"accept-proposal": "ACCEPT", "reject-proposal": "REJECT"}.get(perf, perf.upper())
            tail = " ✗PERDIDO" if not ok else ""
            s = f"[{t:03d}] {a}→{b} {short} {content}"
            s = s[:54 - len(tail)] + tail
            self.text(surf, s, (px + 12, y), r.font_s, col)
            y += 15

        # ---------- leyenda e indicadores (abajo a la izquierda)
        if not opts.get("legend", True):
            items = []
        lw = 520
        if opts.get("legend", True):
            self.panel(surf, pygame.Rect(12, H - 56 - 118, lw, 110))
        y = H - 56 - 110
        items = [] if not opts.get("legend", True) else [((235, 238, 242), "Ambulancia (luz roja/azul)"), ((205, 45, 40), "Bombero"), ((235, 180, 40), "Unidad de escombros"),
                 ((80, 220, 140), "Torre del coordinador de sector"), (tuple(C_DEBRIS), "Calle bloqueada (escombros)"),
                 (tuple(C_FIRE), "Edificio en llamas"), (tuple(C_BURNED + 40), "Edificio colapsado"),
                 (tuple(C_REFUGE), "Refugio"), (tuple(C_DEPOT), "Depósito (agua/combustible)"), ((90, 230, 90), "Civil atrapado: verde sano → rojo crítico")]
        for i, (c, lab) in enumerate(items):
            cx = 24 + (i % 2) * 250
            cy = y + (i // 2) * 20
            pygame.draw.rect(surf, c, (cx, cy + 2, 12, 12), border_radius=3)
            self.text(surf, lab, (cx + 18, cy))
        # ---------- barra inferior
        self.panel(surf, pygame.Rect(12, H - 48, W - 24, 36))
        chips = [("V", "Vista", "CREENCIA" if opts["belief"] else "REAL"), ("K", "Sensor", "ON" if opts["sensor"] else "OFF"),
                 ("I", "INFORM", "ON" if opts["inform"] else "OFF"), ("F", "Seguir", "ON" if opts["follow"] else "OFF"),
                 ("L", "Leyenda", "ON" if opts.get("legend", True) else "OFF")]
        x = 24
        for key, lab, val in chips:
            s = f"[{key}] {lab}: {val}"
            img = r.font_sb.render(s, True, (240, 220, 140))
            pygame.draw.rect(surf, (60, 70, 90), (x - 5, H - 40, img.get_width() + 10, 20), 1, border_radius=4)
            surf.blit(img, (x, H - 38)); x += img.get_width() + 20
        self.text(surf, "[Arrastre] girar [Rueda] zoom [Espacio] pausa [+/-] vel [N/P] agente [1/2/3] política [R] reinicio",
                  (x + 6, H - 38), r.font_s, (180, 195, 215))
        # ---------- aviso de réplica
        if sc.flash and now - sc.flash[0] < 2.5:
            img = r.font_big.render(sc.flash[1], True, (255, 90, 70))
            bg = pygame.Surface((img.get_width() + 30, img.get_height() + 14), pygame.SRCALPHA)
            bg.fill((40, 0, 0, 170))
            cx = (W - pw - 12) // 2
            surf.blit(bg, (cx - bg.get_width() // 2, 112))
            surf.blit(img, (cx - img.get_width() // 2, 119))
        if sim.done:
            s = sim.summary()
            msg = f"FIN DEL EPISODIO · supervivencia {s['survival_rate']*100:.1f} %  ·  quemados {s['burned_pct']:.1f} %  ·  [R] reiniciar  [1/2/3] otra política"
            img = r.font_m.render(msg, True, (255, 235, 120))
            surf.blit(img, ((W - pw - 12) // 2 - img.get_width() // 2, 160))

    def _bar(self, surf, x, y, w, frac, col, label):
        pygame.draw.rect(surf, (50, 60, 78), (x, y, w, 10), border_radius=3)
        pygame.draw.rect(surf, col, (x, y, int(w * max(0, min(1, frac))), 10), border_radius=3)
        self.text(surf, label, (x + w + 6, y - 3))

    def _spark(self, surf, rect, vals):
        pygame.draw.rect(surf, (20, 26, 40), rect, border_radius=4)
        if len(vals) < 2:
            return
        v = np.array(vals[-200:])
        hi = max(1.0, v.max())
        xs = np.linspace(rect.left + 4, rect.right - 4, len(v))
        ys = rect.bottom - 4 - (v / hi) * (rect.height - 8)
        pygame.draw.lines(surf, (200, 160, 255), False, list(zip(xs, ys)), 2)
        self.text(surf, "entropía de la creencia del agente", (rect.left + 6, rect.top + 2), color=(140, 150, 175))


# ------------------------------------------------------------------ bucle principal
def run_demo3d(cfg: Config, ticks_per_s: float = 3.0, size=(1360, 800), screenshot: str | None = None,
               shot_ticks: int = 60, shot_opts: dict | None = None):
    headless = screenshot is not None
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode(size, 0 if headless else pygame.RESIZABLE)
    pygame.display.set_caption("SMRRDU · Rescate urbano multiagente (POMDP + Contract-Net)")
    clock = pygame.time.Clock()
    sc = Scene3D(cfg)
    ren = Renderer()
    hud = HUD(ren)
    opts = {"belief": False, "sensor": True, "inform": False, "follow": False, "labels_mode": True, "legend": True}
    if shot_opts:
        opts.update(shot_opts)
    paused, speed = False, ticks_per_s
    acc, now = 0.0, 0.0
    dragging, last = False, (0, 0)

    if headless:                                   # captura sin ventana (para el README / informe)
        for _ in range(shot_ticks):
            sc.step()
            sc.harvest(now, opts["inform"])
            now += 1.0 / speed
        sc.prev_pos = {a.id: a.pos for a in sc.sim.agents}
        for i in range(12):                        # deja que los rayos de este tick avancen
            now += 0.05
        ren.draw(screen, sc, now - 0.35, 1.0, opts)
        hud.draw(screen, sc, now, opts, speed, False)
        pygame.image.save(screen, screenshot)
        pygame.quit()
        return sc.sim

    running = True
    while running:
        dt = min(0.1, clock.tick(60) / 1000.0)
        now += dt
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode((ev.w, ev.h), pygame.RESIZABLE)
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button == 1:
                    dragging, last = True, ev.pos
                elif ev.button == 4:
                    sc.camera.desired_distance = max(10.0, sc.camera.desired_distance - 2.0)
                elif ev.button == 5:
                    sc.camera.desired_distance = min(70.0, sc.camera.desired_distance + 2.0)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                dx, dy = ev.pos[0] - last[0], ev.pos[1] - last[1]
                last = ev.pos
                sc.camera.yaw -= dx * 0.008
                sc.camera.pitch = min(1.45, max(0.25, sc.camera.pitch + dy * 0.006))
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                    speed = min(30.0, speed * 1.5)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(0.5, speed / 1.5)
                elif k == pygame.K_s and paused and not sc.sim.done:
                    sc.step(); sc.harvest(now, opts["inform"]); acc = 0.999
                elif k == pygame.K_n:
                    sc.sel = (sc.sel + 1) % len(sc.sim.agents); sc.H_hist = []
                elif k == pygame.K_p:
                    sc.sel = (sc.sel - 1) % len(sc.sim.agents); sc.H_hist = []
                elif k == pygame.K_v:
                    opts["belief"] = not opts["belief"]
                elif k == pygame.K_l:
                    opts["legend"] = not opts["legend"]
                elif k == pygame.K_k:
                    opts["sensor"] = not opts["sensor"]
                elif k == pygame.K_i:
                    opts["inform"] = not opts["inform"]
                elif k == pygame.K_f:
                    opts["follow"] = not opts["follow"]
                    if not opts["follow"]:
                        sc.camera.desired_target = np.zeros(3); sc.camera.desired_distance = sc.camera.home_distance
                elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
                    pol = {pygame.K_1: "S1", pygame.K_2: "S2", pygame.K_3: "S3"}[k]
                    sc.reset(sc.cfg.with_(policy=pol)); acc = 0.0
                elif k == pygame.K_r:
                    sc.reset(sc.cfg); acc = 0.0
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            sc.camera.yaw += dt * 1.4
        if keys[pygame.K_RIGHT]:
            sc.camera.yaw -= dt * 1.4
        if keys[pygame.K_UP]:
            sc.camera.pitch = min(1.45, sc.camera.pitch + dt)
        if keys[pygame.K_DOWN]:
            sc.camera.pitch = max(0.25, sc.camera.pitch - dt)

        if not paused and not sc.sim.done:
            acc += dt * speed
            while acc >= 1.0:
                acc -= 1.0
                sc.step()
                sc.harvest(now, opts["inform"])
                if sc.sim.done:
                    break
        if opts["follow"]:
            a = sc.sim.agents[sc.sel]
            x, z = sc._xz(sc.interp(a, min(1.0, acc)))
            sc.camera.desired_target = np.array([x, 0.0, z])
            sc.camera.desired_distance = 14.0
        sc.camera.update(dt)
        alpha = 1.0 if (paused or sc.sim.done) else min(1.0, acc)
        ren.draw(screen, sc, now, alpha, opts)
        hud.draw(screen, sc, now, opts, speed, paused)
        pygame.display.flip()
    pygame.quit()
    return sc.sim
