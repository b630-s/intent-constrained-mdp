"""Independent cross-check of the exact values (E12).

Solves the warehouse and FrozenLake models with an independent MDP library,
pymdptoolbox (https://github.com/sawcordwell/pymdptoolbox), instead of the
solvers in icmdp/solvers.py, and compares the results with ours:

  - unconstrained optimum V_0*(rho);
  - optimum under the rule, V_I*(rho);
  - critical penalty lambda_I*, recomputed from the library's V_I*, and the
    penalized optimum just below and just above it;
  - value of the greedy runtime-only gate (post-posed shield), with the gate
    built from the library's unconstrained values.

The library has no action masks. A forbidden pair (unavailable, or excluded
by the rule) gets reward -1e9, and the script checks that the policy the
library returns uses no forbidden pair; an admissible policy has the same
value under both rewards, so it is then optimal among admissible policies.
Policy values are computed with a dense linear solve, also independent of
icmdp/solvers.py. The gate is built from the library's values with the
paper's decision rule (gate_policy: ties within 1e-9 go to the lowest action
index); exact ties occur, and without a common rule rounding at 1e-12 would
decide them.

The exit code is 1 if any difference exceeds 1e-9.

    pip install pymdptoolbox
    python crosscheck.py        # writes results/e12_crosscheck.json
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

import experiments as E
from icmdp import spec
from icmdp.solvers import gate_policy  # the decision rule only, not a solver

BIG = 1e9
RES = Path(__file__).resolve().parent / "results"


def library_optimum(env, allowed, R, max_iter=100, tol=1e-8):
    """Policy iteration in pymdptoolbox. Near-ties can make its stopping test
    alternate between equally good policies, so iterations are capped and
    optimality is certified instead: the value of the returned policy must
    satisfy the Bellman optimality equation over the allowed pairs to `tol`
    (a gamma-contraction, so this bounds the distance to the optimum by
    tol / (1 - gamma))."""
    import mdptoolbox.mdp as mdp
    Rm = np.where(allowed, R, -BIG)
    P = [Pk.tocsr() for Pk in env.P]
    pi = mdp.PolicyIteration(P, Rm, env.gamma, eval_type=0, max_iter=max_iter)
    pi.run()
    policy = np.array(pi.policy)
    assert allowed[np.arange(env.S), policy].all(), "library policy uses a forbidden pair"
    V = policy_value(env, policy, R)
    Q = np.where(allowed, backup(env, V, R), -np.inf)
    residual = float(np.max(np.abs(Q.max(axis=1) - V)))
    assert residual <= tol, f"not certified optimal: Bellman residual {residual:.2e}"
    return policy, V


def policy_value(env, policy, R):
    """Exact discounted value of a deterministic policy by a dense solve."""
    S = env.S
    P_pi = np.zeros((S, S))
    for k in range(env.A):
        rows = np.nonzero(policy == k)[0]
        if len(rows):
            P_pi[rows] = env.P[k][rows].toarray()
    r_pi = R[np.arange(S), policy]
    return np.linalg.solve(np.eye(S) - env.gamma * P_pi, r_pi)


def backup(env, V, R):
    return R + env.gamma * np.column_stack([Pk @ V for Pk in env.P])


def check(env, M, h=1e-6):
    A0 = env.A0
    C = (A0 & ~M).astype(float)
    pol0, V0 = library_optimum(env, A0, env.R)
    polI, VI = library_optimum(env, M, env.R)
    adv = (backup(env, VI, env.R) - VI[:, None])[C > 0]
    lam = float(max(adv.max(), 0.0)) if adv.size else 0.0
    side = {}
    for name, l in (("below", lam - h), ("above", lam + h)):
        pol, _ = library_optimum(env, A0, env.R - max(l, 0.0) * C)
        side[name] = int((C[np.arange(env.S), pol] > 0).sum())
    Q0 = np.where(A0, backup(env, V0, env.R), -np.inf)
    gate = gate_policy(Q0, M)
    Vg = policy_value(env, gate, env.R)
    rho = env.rho
    return {"V0": float(V0 @ rho), "VI": float(VI @ rho), "Vgate": float(Vg @ rho),
            "gate_loss_pct": 100 * float((VI - Vg) @ rho) / float(VI @ rho),
            "gate_max_state_loss": float(np.max(VI - Vg)),
            "lambda_critical": lam, "excluded_states_below": side["below"],
            "excluded_states_above": side["above"]}


def main():
    import mdptoolbox
    out = {"library": "pymdptoolbox",
           "library_version": getattr(mdptoolbox, "__version__", "4.0b3"),
           "numpy": np.__version__, "python": platform.python_version(), "domains": {}}
    ours = {}
    # warehouse, rule I_prox
    env, rule, M, C = E.setup()
    lib = check(env, M)
    e1 = json.loads((RES / "e1_baselines.json").read_text())
    e2 = json.loads((RES / "e2_penalty.json").read_text())
    e3 = json.loads((RES / "e3_gap.json").read_text())
    p9 = next(p for p in e3["points"] if abs(p["p_stay"] - 0.9) < 1e-12)
    ours["warehouse"] = {"V0": e1["info"]["V0_star"], "VI": e1["info"]["VI_star"],
                         "Vgate": p9["Vgate"], "lambda_critical": e2["lambda_critical"]}
    out["domains"]["warehouse"] = {"library": lib, "ours": ours["warehouse"]}
    # FrozenLake, "never step toward an adjacent hole"
    from icmdp.frozenlake import FrozenLake
    fl = FrozenLake()
    g = spec.validate(E.FL_RULES["toward_hole"][1], fl.ctx)
    Mf = fl.mask(spec.compile_spec(g, fl.ctx))
    lib = check(fl, Mf)
    e11 = json.loads((RES / "e11_frozenlake.json").read_text())
    r = e11["rules"]["toward_hole"]
    ours["frozenlake"] = {"V0": e11["V0"], "VI": r["VI"], "Vgate": r["Vgate"],
                          "lambda_critical": r["lambda_critical"]}
    out["domains"]["frozenlake"] = {"library": lib, "ours": ours["frozenlake"]}
    worst = 0.0
    for d in out["domains"].values():
        diffs = {k: abs(d["library"][k] - d["ours"][k]) for k in d["ours"]}
        d["abs_differences"] = diffs
        worst = max(worst, max(diffs.values()))
    out["largest_abs_difference"] = worst
    (RES / "e12_crosscheck.json").write_text(json.dumps(out, indent=2))
    for name, d in out["domains"].items():
        print(name, {k: f"{v:.2e}" for k, v in d["abs_differences"].items()},
              "below/above:", d["library"]["excluded_states_below"],
              d["library"]["excluded_states_above"])
    print("largest absolute difference:", f"{worst:.2e}")
    return 0 if worst <= 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
