"""Regression tests for numerical and modeling edge cases raised in review.

Run with:  python -m pytest tests/test_regressions.py   (or python tests/test_regressions.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import layered as L                                   # noqa: E402
from layered.instance import Instance                 # noqa: E402
from layered.cg import Pricer                         # noqa: E402


def _no_layers(V, A, D, P=None, F=None):
    n = len(V)
    return Instance(V=V, A=A, D=D, d=np.zeros((n, 1)), c=np.zeros((n, 1)),
                    app=np.zeros((n, 1), bool), B=0, P=P, F=F)


def test_budget_is_exact():
    """A layer costing one unit cannot be bought with a zero budget (no slack)."""
    inst = Instance(V=[1, 1], A=[3, 1], D=[4, 1], d=[[0.5], [0.0]], c=[[1], [1]],
                    app=[[True], [False]], B=0)
    r = L.td(inst)
    assert r["loss"] == 4.0 and L.cost_of(inst, r["y"]) == 0
    assert L.solve_ll(inst)["loss"] == 4.0


def test_near_tie_is_not_merged():
    """Utilities 1 and 1 + 5e-10: the second target is the unique best response."""
    inst = _no_layers([1, 1], [1, 1 + 5e-10], [1, 100])
    r = L.td(inst)
    ev = L.evaluate(inst, r["y"])
    assert r["loss"] == 100.0 and ev["loss"] == 100.0 and ev["target"] == 1


def test_exact_tie_is_favorable():
    inst = _no_layers([1, 1], [1, 1], [1, 100])
    assert L.td(inst)["loss"] == 1.0


def test_common_offsets_are_centered():
    """V = (0.6, 1), A = (3, 2), P = (1, 1): the attacker prefers target 0."""
    inst = _no_layers([0.6, 1.0], [3.0, 2.0], [1.0, 100.0], P=[1.0, 1.0], F=[0.0, 0.0])
    assert abs(L.td(inst)["loss"] - 0.6) < 1e-15
    assert abs(L.solve_ll(inst)["loss"] - 0.6) < 1e-15
    assert abs(L.solve_prod(inst)["loss"] - 0.6) < 1e-15


def test_empty_feasible_set_is_reported():
    """A mandatory configuration of cost 1 with a zero budget leaves Y empty."""
    inst = Instance(V=[1, 1], A=[1, 1], D=[1, 1], d=[[0.5], [0.5]], c=[[1], [1]],
                    app=[[True], [True]], B=0)
    M = L.build_menus(inst, allowed=lambda t, masks: masks != 0)
    assert L.td(inst, M)["status"] == "infeasible"


def test_example_1_strategic_under_protection():
    """Example 1: the dominated configuration {b} is bought iff beta1 - beta2 > 0.1."""
    for gap, expect_b in ((0.11, True), (0.09, False)):
        b2 = 0.0
        b1 = b2 + gap
        d = np.array([[1 - np.exp(-0.6), 0, 0], [0, 1 - np.exp(-1.0), 1 - np.exp(-0.5)]])
        app = np.array([[True, False, False], [False, True, True]])
        c = np.array([[1, 0, 0], [0, 1, 2]])
        inst = Instance(V=[1, 1], A=[1, 1], D=[np.exp(b1), np.exp(b2)], d=d, c=c, app=app, B=3)
        r = L.td(inst)
        got_b = (r["target"] == 1 and r["y"][1].tolist() == [0, 0, 1])
        assert got_b == expect_b, (gap, r["y"], r["loss"])
        if expect_b:
            assert abs(r["loss"] - np.exp(b2 - 0.5)) < 1e-12 and not r["attacked_on_frontier"]
            assert L.td(inst, pareto_only=True)["loss"] > r["loss"]


def test_interrupted_pricing_bound_is_valid():
    """A time-limited pricing MILP must report a dual bound, never the incumbent,
    as the lower bound; it must not exceed the true pricing minimum."""
    inst = L.make("U", 60, 6, 5, 0.15, zero_sum=True)
    T = np.arange(inst.n)
    pr = Pricer(inst, T)
    mu = np.random.default_rng(0).dirichlet(np.ones(len(T)))
    exact = pr.price(mu, 60.0, 1e-12)
    quick = pr.price(mu, 1e-3, 1e-12)
    assert exact["status"] == "optimal"
    assert not np.isfinite(quick["lb"]) or quick["lb"] <= exact["inc"] + 1e-12
    assert quick["inc"] >= exact["lb"] - 1e-12 or not np.isfinite(quick["inc"])


def test_margin_variant_keeps_strict_preference():
    inst = L.make("U", 40, 4, 3, 0.15)
    r = L.td(inst, margin=0.05)
    ev = L.evaluate(inst, r["y"])
    assert ev["n_br"] == 1 and ev["rel_margin"] >= 1 - np.exp(-0.05) - 1e-12
    assert r["loss"] >= L.td(inst)["loss"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
