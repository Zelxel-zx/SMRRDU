"""Demostración en vivo de la simulación.

Ejemplos:
    python scripts/run_demo.py                       # S3 con parámetros por defecto
    python scripts/run_demo.py --policy S1 --seed 3
    python scripts/run_demo.py --p-fn 0.4 --p-loss 0.5 --gamma 0.99
    python scripts/run_demo.py --save demo.gif --frames 150    # exportar sin ventana
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smrrdu.config import Config  # noqa: E402
from smrrdu.viz import run_viz  # noqa: E402


def build_config(args) -> Config:
    cfg = Config.from_json(args.config) if args.config else Config()
    overrides = {"policy": args.policy, "seed": args.seed, "gamma": args.gamma, "p_fn": args.p_fn,
                 "p_loss": args.p_loss, "planner": args.planner, "horizon": args.horizon}
    return cfg.with_(**{k: v for k, v in overrides.items() if v is not None})


def main():
    ap = argparse.ArgumentParser(description="SMRRDU – demostración en tiempo real")
    ap.add_argument("--policy", choices=["S1", "S2", "S3"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--p-fn", type=float, dest="p_fn")
    ap.add_argument("--p-loss", type=float, dest="p_loss")
    ap.add_argument("--planner", choices=["vi", "pi"])
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--config", help="archivo JSON con parámetros (ver configs/)")
    ap.add_argument("--speed", type=int, default=1, help="ticks por cuadro")
    ap.add_argument("--interval", type=int, default=120, help="ms entre cuadros")
    ap.add_argument("--save", help="exportar a .gif o .png en lugar de abrir ventana")
    ap.add_argument("--frames", type=int, help="cuadros a exportar con --save")
    args = ap.parse_args()
    cfg = build_config(args)
    sim = run_viz(cfg, steps_per_frame=args.speed, interval_ms=args.interval, save=args.save, frames=args.frames)
    s = sim.summary()
    print(f"\nResumen ({cfg.policy}, semilla {cfg.seed}, tick {sim.world.tick}):")
    for k in ("civilians", "rescued", "dead", "survival_rate", "mean_response", "burned_pct", "route_avail"):
        v = s[k]
        print(f"  {k:<16} {v:.3f}" if isinstance(v, float) else f"  {k:<16} {v}")


if __name__ == "__main__":
    main()
