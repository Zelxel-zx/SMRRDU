"""Parámetros del escenario y de los agentes.

Cada campo corresponde a una variable del análisis de la Fase I
(E1..E6 externas, I1..I6 internas). Se pueden sobrescribir desde la
línea de comandos o desde un archivo JSON (ver ``Config.from_json``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace


@dataclass
class Config:
    # --- Escenario -------------------------------------------------------
    size: int = 20                  # grilla size x size (calles cada 3 celdas)
    horizon: int = 300              # H: ticks por episodio
    seed: int = 0

    # --- Variables externas ----------------------------------------------
    p_r: float = 0.02               # E1: prob. de réplica por tick
    aftershock_radius: int = 4      # radio de daño de una réplica
    q_block: float = 0.30           # prob. de bloquear una calle dentro del radio
    q_trap: float = 0.10            # prob. de nuevos atrapados en un edificio dentro del radio
    q_ignite: float = 0.05          # prob. de que una réplica encienda un edificio
    initial_block: float = 0.12     # fracción de calles bloqueadas tras el sismo principal
    initial_fires: int = 4          # incendios iniciales
    p_f: float = 0.08               # E2: prob. base de propagación del fuego
    fire_growth: float = 0.04       # aumento de intensidad por tick
    p_fn: float = 0.20              # E3: prob. de no detectar (falso negativo)
    p_fp: float = 0.02              # prob. de falso positivo del sensor
    sensor_radius: int = 3          # ρ: radio de percepción (Chebyshev)
    delta: float = 0.35             # E4: pérdida de salud por tick
    n_civilians: int = 30           # E5: civiles atrapados iniciales
    p_loss: float = 0.20            # E6: prob. de pérdida de un mensaje

    # --- Variables internas -----------------------------------------------
    capacity: int = 2               # I1: civiles por ambulancia
    fuel_max: float = 220.0         # I3: combustible (1 por movimiento)
    water_max: float = 12.0         # I3: cargas de agua de un bombero
    gamma: float = 0.95             # I5: factor de descuento
    n_ambulances: int = 4           # I6: composición de la flota
    n_firefighters: int = 4
    n_debris: int = 4
    n_sectors: int = 4              # coordinadores de sector (2x2)

    # --- Planificación ------------------------------------------------------
    policy: str = "S3"              # S1 | S2 | S3
    planner: str = "vi"             # vi | pi (iteración de valores o de políticas)
    vi_eps: float = 1e-3
    slip: float = 0.05              # prob. de que un movimiento falle (ruido de actuación)
    replan_every: int = 4
    explore_bonus: float = 0.6      # recompensa por reducir entropía (agentes ociosos)
    contract_net: bool = True       # S3: asignación de tareas por Contract-Net
    share_every: int = 3            # S3: cada cuántos ticks el coordinador difunde su creencia

    # --- Acciones -------------------------------------------------------------
    clear_ticks: int = 3            # ticks para despejar un escombro
    rescue_ticks: int = 2           # ticks para extraer a un civil
    extinguish_power: float = 0.35  # reducción de intensidad por acción

    # --- Registro ---------------------------------------------------------------
    log_msgs: bool = False          # guardar cada mensaje FIPA-ACL (ver Simulation.save_message_log)

    extra: dict = field(default_factory=dict)

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"Parámetros desconocidos en {path}: {sorted(unknown)}")
        return cls(**data)
