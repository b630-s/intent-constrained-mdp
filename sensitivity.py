"""Sensitivity of the main effects to the instance (E8).

Re-solves the warehouse ICMDP on variant floors and parameters and reports,
for each, the runtime-only gap V_I* - V_gate, the smallest
penalty on a grid that reproduces the rule and the exact critical penalty, and the value loss
of the stale policy after the wet-floor update.
Writes results/e8_sensitivity.json.
"""
from __future__ import annotations

import numpy as np

import experiments as E
from icmdp import solvers as S
from icmdp.warehouse import Warehouse, make_layout

VARIANTS = {
    "default": {},
    "longer floor (19 cols)": dict(layout=make_layout(length=19), worker_cols=(4, 16)),
    "shallower shelves (3 rows)": dict(layout=make_layout(shelf_rows=3)),
    "gamma = 0.9": dict(gamma=0.9),
    "gamma = 0.98": dict(gamma=0.98),
    "fast = 2 cells": dict(fast_cells=2),
    "moving worker (p_stay = 0.5)": dict(p_stay=0.5),
}


def run_variant(kw):
    env = Warehouse(**{**E.DEFAULT, **kw})
    rule = E.compile_instr(env, "prox")
    M = env.mask(rule)
    C = (env.A0 & ~M).astype(float)
    r0, rI = S.solve_exact(env, env.A0), S.solve_exact(env, M)
    VI = float(rI.V @ env.rho)
    Vg = float(S.evaluate(env, S.one_hot(env, S.gate_policy(r0.Q, M))) @ env.rho)
    thr = (env.Rmax - env.Rmin) / (1 - env.gamma)
    # first grid value with zero discounted violations from rho, and first
    # with no excluded action chosen in any state (a grid search, not the
    # exact threshold)
    lam_ok = lam_glob = None
    for lam in np.logspace(-2, np.log10(2 * thr), 40):
        rl = S.solve_exact(env, env.A0, R=env.R - lam * C)
        if lam_ok is None and float(S.evaluate(env, S.one_hot(env, rl.policy), C) @ env.rho) < 1e-9:
            lam_ok = float(lam)
        if (C[np.arange(env.S), rl.policy] > 0).sum() == 0:
            lam_glob = float(lam)
            break
    crit = E.critical_penalty(env, M, C)["lambda_critical"]
    rule2 = E.compile_instr(env, "wet", version=1)
    M2 = env.mask(rule2)
    V2 = S.solve_exact(env, M2)
    stale = S.gate_policy(rI.Q, M2)
    Vs = float(S.evaluate(env, S.one_hot(env, stale)) @ env.rho)
    return {"S": env.S, "V0": float(r0.V @ env.rho), "VI": VI, "Vgate": Vg,
            "gap_pct": 100 * (VI - Vg) / abs(VI), "threshold": thr,
            "lambda_first_ok": lam_ok, "lambda_first_global": lam_glob, "lambda_critical": crit, "V2": float(V2.V @ env.rho), "V_stale": Vs}


def e8_sensitivity():
    out = {}
    for name, kw in VARIANTS.items():
        out[name] = run_variant(kw)
        r = out[name]
        print(f"{name:30s} S={r['S']:5d} gap={r['gap_pct']:5.1f}% "
              f"lambda_ok={r['lambda_first_ok']} thr={r['threshold']:.0f} "
              f"V2={r['V2']:.2f} Vstale={r['V_stale']:.2f}", flush=True)
    return E.save("e8_sensitivity", out)


if __name__ == "__main__":
    e8_sensitivity()
