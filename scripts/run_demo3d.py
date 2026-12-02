"""Demostración 3D en vivo (PyGame), con el mismo simulador de los experimentos.

Ejemplos:
    python scripts/run_demo3d.py                         # S3, parámetros por defecto
    python scripts/run_demo3d.py --policy S1 --seed 3
    python scripts/run_demo3d.py --p-fn 0.4 --p-loss 0.5 # más ruido y pérdida de mensajes
    python scripts/run_demo3d.py --screenshot demo3d.png --ticks 60   # captura sin ventana

Teclas: arrastrar/flechas orbitar · rueda zoom · espacio pausa · +/- velocidad · S paso
        N/P agente · V realidad/creencia · K sensor · I mensajes INFORM · F seguir agente
        1/2/3 reiniciar con S1/S2/S3 · R reiniciar · Esc salir
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smrrdu.config import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="SMRRDU – demostración 3D")
    ap.add_argument("--policy", choices=["S1", "S2", "S3"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--p-fn", type=float, dest="p_fn")
    ap.add_argument("--p-loss", type=float, dest="p_loss")
    ap.add_argument("--planner", choices=["vi", "pi"])
    ap.add_argument("--config", help="archivo JSON con parámetros (ver configs/)")
    ap.add_argument("--speed", type=float, default=3.0, help="ticks de simulación por segundo")
    ap.add_argument("--screenshot", help="guardar una captura PNG sin abrir ventana")
    ap.add_argument("--ticks", type=int, default=60, help="tick de la captura (con --screenshot)")
    ap.add_argument("--belief", action="store_true", help="captura en vista de creencia")
    args = ap.parse_args()
    cfg = Config.from_json(args.config) if args.config else Config()
    ov = {"policy": args.policy, "seed": args.seed, "gamma": args.gamma, "p_fn": args.p_fn,
          "p_loss": args.p_loss, "planner": args.planner}
    cfg = cfg.with_(**{k: v for k, v in ov.items() if v is not None})

    from smrrdu.viz3d import run_demo3d
    sim = run_demo3d(cfg, ticks_per_s=args.speed, screenshot=args.screenshot, shot_ticks=args.ticks,
                     shot_opts={"belief": args.belief})
    s = sim.summary()
    print(f"\nResumen ({cfg.policy}, semilla {cfg.seed}, tick {sim.world.tick}):")
    for k in ("civilians", "rescued", "dead", "survival_rate", "burned_pct", "utility"):
        v = s[k]
        print(f"  {k:<14} {v:.3f}" if isinstance(v, float) else f"  {k:<14} {v}")


if __name__ == "__main__":
    main()
