"""Pruebas rápidas del núcleo:  python -m pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smrrdu.belief import Belief, binary_entropy  # noqa: E402
from smrrdu.config import Config  # noqa: E402
from smrrdu.planning import GridMDP  # noqa: E402
from smrrdu.sim import Simulation  # noqa: E402
from smrrdu.world import World  # noqa: E402


def make_world(**kw):
    cfg = Config(**kw)
    return World(cfg, np.random.default_rng(cfg.seed))


def test_bayes_update_matches_formula():
    w = make_world(p_fn=0.2, p_fp=0.05)
    b = Belief(w)
    prior = np.array([0.3])
    post = b._bayes(prior, np.array([True]))
    expected = 0.8 * 0.3 / (0.8 * 0.3 + 0.05 * 0.7)
    assert abs(post[0] - expected) < 1e-4
    post0 = b._bayes(prior, np.array([False]))
    expected0 = 0.2 * 0.3 / (0.2 * 0.3 + 0.95 * 0.7)
    assert abs(post0[0] - expected0) < 1e-4


def test_entropy_decreases_with_observation():
    w = make_world()
    b = Belief(w)
    h0 = b.entropy()
    b.update(w.observe((9, 9)))
    assert b.entropy() < h0
    assert abs(binary_entropy(np.array([0.5]))[0] - 1.0) < 1e-9


def test_value_and_policy_iteration_agree():
    w = make_world()
    mdp = GridMDP(w.passable_static)
    R = np.zeros((w.n, w.n))
    R[9, 9] = 5.0
    pb = w.blocked.astype(float)
    V1, Q1, _ = mdp.value_iteration(pb, R, 0.9, eps=1e-6)
    V2, Q2, _ = mdp.policy_iteration(pb, R, 0.9)
    assert np.abs(V1 - V2).max() < 1e-3


def test_policy_moves_toward_goal():
    w = make_world(initial_block=0.0)
    mdp = GridMDP(w.passable_static)
    R = np.zeros((w.n, w.n))
    R[0, 9] = 5.0
    _, Q, _ = mdp.value_iteration(np.zeros((w.n, w.n)), R, 0.95)
    ranked, _ = mdp.ranked_actions(Q, (0, 0))
    assert ranked[0] == 2          # Este


def test_common_random_numbers_same_scenario():
    a = Simulation(Config(policy="S1", seed=3, horizon=40))
    b = Simulation(Config(policy="S3", seed=3, horizon=40))
    a.run()
    b.run()
    shocks = lambda s: [e for e in s.world.events if e[1] == "réplica"]  # noqa: E731
    assert shocks(a) == shocks(b)


def test_all_policies_run():
    for pol in ("S1", "S2", "S3"):
        s = Simulation(Config(policy=pol, seed=1, horizon=30)).run()
        assert 0.0 <= s["survival_rate"] <= 1.0
        assert s["civilians"] > 0


def test_message_log_records_every_message():
    sim = Simulation(Config(policy="S3", seed=1, horizon=15, log_msgs=True))
    sim.run()
    log = sim.bus.log
    assert len(log) == sim.bus.sent
    assert sum(1 - m["delivered"] for m in log) == sim.bus.lost
    assert {"cfp", "inform"} <= {m["performative"] for m in log}


def test_logging_and_utility_do_not_change_dynamics():
    a = Simulation(Config(policy="S3", seed=2, horizon=40)).run()
    b = Simulation(Config(policy="S3", seed=2, horizon=40, log_msgs=True)).run()
    assert a["rescued"] == b["rescued"] and a["msgs_sent"] == b["msgs_sent"]
    sim = Simulation(Config(policy="S1", seed=2, horizon=40))
    sim.run()
    assert abs(sim.utility - sum(h["reward"] for h in sim.history)) < 1e-9
    assert sim.utility == sim.history[-1]["utility"]


def test_demo3d_renders_headless(tmp_path):
    import pytest
    pytest.importorskip("pygame")
    from smrrdu.viz3d import run_demo3d
    out = tmp_path / "demo3d.png"
    sim = run_demo3d(Config(seed=0), screenshot=str(out), shot_ticks=10)
    assert out.exists() and out.stat().st_size > 10_000
    assert sim.world.tick == 10
