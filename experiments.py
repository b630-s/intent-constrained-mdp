"""Experiments for the paper's evaluation. Each function checks one result and
writes a JSON file to results/. Run all with:  python run_all.py

E1  baselines on the warehouse task
E2  penalty sweep and exact critical penalty
E3  runtime-only gap versus worker behavior
E4  versioned updates: warm-started versus cold replanning after a large and
    a small tightening and a loosening; enforcement timing (scheduled switch)
E5  perception noise and robust enforcement
E6  validation and static checks
E7  masked, penalized, Lagrangian, and unconstrained Q-learning
E9  versioned activation from complete specifications: tightening with
    replanning pending, rejected instructions on hold, out-of-order planner
    results
E11 second domain: FrozenLake 8x8 (slippery), a standard tabular benchmark
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from icmdp import rules, solvers as S, spec
from icmdp.runtime import Gate, Noise, Proposal, Version, rollout
from icmdp.warehouse import ACTIONS, FAST, Warehouse

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)
DEFAULT = dict(p_stay=0.9)


def save(name, obj):
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=float))
    print(f"wrote {path}")
    return obj


def compile_instr(env, *keys, version=0):
    raw = [p for k in keys for p in rules.INSTRUCTIONS[k][1]]
    g = spec.validate(raw, env.ctx)
    return spec.compile_spec(g, env.ctx, version)


def setup(**kw):
    env = Warehouse(**{**DEFAULT, **kw})
    rule = compile_instr(env, "prox")
    M = env.mask(rule)
    C = (env.A0 & ~M).astype(float)
    return env, rule, M, C


def exact_metrics(env, pi, C):
    """Exact discounted return and discounted violation count from rho."""
    return {"V": float(S.evaluate(env, pi) @ env.rho),
            "Cviol": float(S.evaluate(env, pi, C) @ env.rho)}


def mc_metrics(env, version, proposal, gate_mode, runs, T, seed, noise=Noise()):
    gate = Gate(env, gate_mode)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("viol_rate", "deliv_per_1000", "fast_rate",
                           "override_rate", "fallback_rate", "blocked_rate", "return")}
    for _ in range(runs):
        tr = rollout(env, [version], [proposal], gate, T, rng, noise)
        out["viol_rate"].append(tr.violation.mean())
        out["deliv_per_1000"].append(1000 * tr.deliveries.sum() / T)
        out["fast_rate"].append(tr.fast.mean())
        out["override_rate"].append(tr.overridden.mean())
        out["fallback_rate"].append(tr.fallback.mean())
        out["blocked_rate"].append(tr.blocked.mean())
        out["return"].append(tr.discounted_return(env.gamma))
    return {k: [float(np.mean(v)), float(np.std(v) / np.sqrt(len(v)))]
            for k, v in out.items()}


# ---------------------------------------------------------------------------
def e1_baselines(runs=200, T=500, seed=1):
    env, rule, M, C = setup()
    ver = Version(0, rule, M)
    # timings: median of `reps` repetitions on the same machine (see
    # results/environment.json); the LP time is the HiGHS call only, the VI
    # time is the whole of value iteration at eps = 1e-6
    reps = 5
    t_unc = []
    for _ in range(reps):
        t0 = time.perf_counter(); r0 = S.solve_exact(env, env.A0); t_unc.append(time.perf_counter() - t0)
    t_vi = []
    for _ in range(reps):
        t0 = time.perf_counter(); rI = S.value_iteration(env, M, eps=1e-6); t_vi.append(time.perf_counter() - t0)
    t_unc, t_vi = float(np.median(t_unc)), float(np.median(t_vi))
    rI_exact = S.solve_exact(env, M)
    rows = {}

    def add(name, det_policy, Q, gate_mode, extra=None):
        # exact value of the executed decision rule (gated if a gate is used)
        executed = det_policy if gate_mode == "none" else _gated(det_policy, Q, M)
        row = exact_metrics(env, S.one_hot(env, executed), C)
        row.update(mc_metrics(env, ver, Proposal(0, det_policy, Q), gate_mode, runs, T, seed))
        row.update(extra or {})
        rows[name] = row

    add("unconstrained", r0.policy, r0.Q, "none", {"solve_s": t_unc})
    for lam in (1.0, 10.0):
        rl = S.solve_exact(env, env.A0, R=env.R - lam * C)
        add(f"penalty_{lam:g}", rl.policy, rl.Q, "none")
    t_lp = []
    for _ in range(reps):
        pi_lp, v_lp, t, msg = S.cmdp_lp(env, C, 0.0); t_lp.append(t)
    t_lp = float(np.median(t_lp))
    # the occupancy policy is deterministic in every state on this instance,
    # so its argmax decision rule is the same policy; that rule is used for
    # both the exact evaluation and the rollouts
    lp_det = bool((pi_lp.max(axis=1) >= 1 - 1e-9).all())
    det_lp = pi_lp.argmax(axis=1)
    row = exact_metrics(env, S.one_hot(env, det_lp), C)
    row.update(mc_metrics(env, ver, Proposal(0, det_lp, rI_exact.Q), "none", runs, T, seed))
    row.update({"solve_s": t_lp, "lp_objective": v_lp, "lp_status": msg,
                "lp_policy_deterministic": lp_det,
                "V_occupancy_policy": exact_metrics(env, pi_lp, C)["V"]})
    rows["cmdp_zero_budget"] = row
    add("runtime_gate_only", r0.policy, r0.Q, "point")
    add("icmdp_no_gate", rI.policy, rI.Q, "none", {"solve_s": t_vi, "iters": rI.iters})
    add("icmdp_with_gate", rI.policy, rI.Q, "point")
    info = {"S": env.S, "A": env.A, "gamma": env.gamma, "Rmax": env.Rmax,
            "Rmin": env.Rmin, "excluded_pairs": int(C.sum()),
            "V0_star": float(r0.V @ env.rho), "VI_star": float(rI_exact.V @ env.rho),
            "runs": runs, "T": T, "timing_reps": reps,
            "VI_gap_icmdp_vi": float(np.max(np.abs(rI.V - rI_exact.V))),
            "VI_gap_lp": float(abs(v_lp - rI_exact.V @ env.rho))}
    return save("e1_baselines", {"info": info, "rows": rows})


def _gated(det_policy, Q, M):
    """Deterministic decision rule executed by the runtime gate with exact state."""
    out = det_policy.copy()
    bad = ~M[np.arange(len(det_policy)), det_policy]
    out[bad] = S.gate_policy(Q, M)[bad]
    return out


# ---------------------------------------------------------------------------
def e2_penalty(n=33):
    env, rule, M, C = setup()
    delta = env.Rmax - env.Rmin
    thr = delta / (1 - env.gamma)
    VI = float(S.solve_exact(env, M).V @ env.rho)
    lams = np.concatenate([[0.0], np.logspace(-2, np.log10(2 * thr), n)])
    pts = []
    for lam in lams:
        rl = S.solve_exact(env, env.A0, R=env.R - lam * C)
        m = exact_metrics(env, S.one_hot(env, rl.policy), C)
        m["excluded_freq"] = float(np.mean(C[np.arange(env.S), rl.policy][env.rho > 0]))
        # global criterion: states (anywhere in S) where the optimum is excluded
        m["excluded_states"] = int((C[np.arange(env.S), rl.policy] > 0).sum())
        pts.append({"lambda": float(lam), **m})
    # first grid value meeting each criterion (a grid search, not the exact
    # threshold): zero discounted violations from rho, and no excluded
    # action chosen in any state
    lam_zero = next((p["lambda"] for p in pts if p["Cviol"] < 1e-9), None)
    lam_glob = next((p["lambda"] for p in pts if p["excluded_states"] == 0), None)
    crit = critical_penalty(env, M, C)
    return save("e2_penalty", {"delta": delta, "threshold": thr, "VI_star": VI,
                               "points": pts, "lambda_first_zero": lam_zero,
                               "lambda_first_global": lam_glob, **crit})


def critical_penalty(env, M, C, h=1e-6):
    """Exact critical penalty: the largest advantage, under
    V_I*, of a baseline-available excluded action,
        lambda* = max_{(s,a): C_I(s,a)=1} [R(s,a) + gamma P_a V_I*(s) - V_I*(s)]^+.
    Checked by solving the penalized MDP just below and just above it."""
    VI = S.solve_exact(env, M).V
    adv = (S.backup(env, VI) - VI[:, None])[C > 0]
    lam = float(max(adv.max(), 0.0))
    side = {}
    for name, l in (("below", lam - h), ("above", lam + h)):
        rl = S.solve_exact(env, env.A0, R=env.R - max(l, 0.0) * C)
        side[name] = int((C[np.arange(env.S), rl.policy] > 0).sum())
    return {"lambda_critical": lam, "excluded_states_below": side["below"],
            "excluded_states_above": side["above"]}


# ---------------------------------------------------------------------------
def e3_gap(p_values=(0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98)):
    pts = []
    for p in p_values:
        env, rule, M, C = setup(p_stay=p)
        r0, rI = S.solve_exact(env, env.A0), S.solve_exact(env, M)
        pg = S.gate_policy(r0.Q, M)
        Vg = float(S.evaluate(env, S.one_hot(env, pg)) @ env.rho)
        # the gate's value under the best and the worst choice among tied actions
        Vb, Vw, n_ties = S.gate_tie_range(env, r0.Q, M)
        pts.append({"p_stay": p, "V0": float(r0.V @ env.rho),
                    "VI": float(rI.V @ env.rho), "Vgate": Vg,
                    "Vgate_best_tie": float(Vb @ env.rho),
                    "Vgate_worst_tie": float(Vw @ env.rho), "tie_states": n_ties,
                    "override_states": int((~M[np.arange(env.S), r0.policy]).sum())})
    # a rule that never binds on the unconstrained optimum costs the gate nothing
    env, _, _, _ = setup()
    rule_d = compile_instr(env, "doorway")
    Md = env.mask(rule_d)
    r0, rI = S.solve_exact(env, env.A0), S.solve_exact(env, Md)
    binds = int((~Md[np.arange(env.S), r0.policy]).sum())
    Vg = float(S.evaluate(env, S.one_hot(env, S.gate_policy(r0.Q, Md))) @ env.rho)
    harmless = {"rule": "doorway", "binding_states": binds, "V0": float(r0.V @ env.rho),
                "VI": float(rI.V @ env.rho), "Vgate": Vg}
    env, *_ = setup()
    bound = env.gamma * (env.Rmax - env.Rmin) / (1 - env.gamma)
    return save("e3_gap", {"points": pts, "harmless": harmless, "worst_case_bound": bound})


# ---------------------------------------------------------------------------
def e4_updates(runs=300, T=600, t_wet=200, t_dry=400, opt_latency=40, seed=3):
    env, rule1, M1, _ = setup()
    t0 = time.perf_counter()
    rule2 = compile_instr(env, "wet", version=1)
    ok, _ = spec.check_feasible(rule2.spec, env.ctx)
    tight = spec.at_least_as_restrictive(rule2.spec, rule1.spec, env.ctx)
    loose = spec.at_least_as_restrictive(rule1.spec, rule2.spec, env.ctx)
    t_activate = time.perf_counter() - t0
    t0 = time.perf_counter(); M2 = env.mask(rule2); t_mask = time.perf_counter() - t0
    V1, V2 = S.solve_exact(env, M1), S.solve_exact(env, M2)
    # a small tightening: the proximity threshold raised from 2 m to 2.5 m
    prox25 = [{"type": "prohibit", "actions": list(FAST),
               "when": {"atom": {"field": "dhum", "op": "<=", "value": 2.5, "unit": "m"}}}]
    g25 = spec.validate(prox25, env.ctx)
    M3 = env.mask(spec.compile_spec(g25, env.ctx, 2))
    V3 = S.solve_exact(env, M3)
    small_tight = spec.at_least_as_restrictive(g25, rule1.spec, env.ctx)
    conv = {}
    for name, Mn, Vold, Vnew, tightening in (("tighten", M2, V1, V2, True),
                                             ("tighten_small", M3, V1, V3, True),
                                             ("loosen", M1, V2, V1, False)):
        warm = S.value_iteration(env, Mn, V0=Vold.V, eps=1e-6, record=True)
        cold = S.value_iteration(env, Mn, V0=None, eps=1e-6, record=True)
        gap0 = float(np.max(np.abs(Vold.V - Vnew.V)))
        err_w = [float(np.max(np.abs(v - Vnew.V))) for v in warm.trace]
        err_c = [float(np.max(np.abs(v - Vnew.V))) for v in cold.trace]
        diffs = np.diff(np.array(warm.trace), axis=0)
        mono = (bool((diffs <= 1e-12).all()) if tightening
                else bool((diffs >= -1e-12).all()))
        above = bool(all((v >= Vnew.V - 1e-9).all() for v in warm.trace)) \
            if tightening else bool(all((v <= Vnew.V + 1e-9).all() for v in warm.trace))
        # signed errors (largest and smallest of V_k - V*_new over states):
        # after a tightening, warm iterates stay above V*_new; cold iterates
        # carry no such guarantee
        sw = [(float((v - Vnew.V).max()), float((v - Vnew.V).min())) for v in warm.trace]
        sc = [(float((v - Vnew.V).max()), float((v - Vnew.V).min())) for v in cold.trace]
        conv[name] = {"warm_iters": warm.iters, "cold_iters": cold.iters,
                      "warm_s": warm.seconds, "cold_s": cold.seconds,
                      "err_warm": err_w, "err_cold": err_c, "init_gap": gap0,
                      "init_gap_cold": float(np.max(np.abs(Vnew.V))),
                      "signed_warm": sw, "signed_cold": sc,
                      "monotone": mono, "bound_side_ok": above,
                      "bound": [gap0 * env.gamma ** k for k in range(len(err_w))]}
    conv["tighten_small"]["certified_tightening"] = bool(small_tight)
    # value of the stale proposal behind the new gate
    stale = S.gate_policy(V1.Q, M2)
    V_stale = float(S.evaluate(env, S.one_hot(env, stale)) @ env.rho)
    # closed-loop timeline: I1 -> I2 at t_wet, I2 -> I1 at t_dry; the revised
    # proposal arrives opt_latency decisions after each activation.
    versions = [Version(0, rule1, M1), Version(t_wet, rule2, M2), Version(t_dry, rule1, M1)]
    props = [Proposal(0, V1.policy, V1.Q),
             Proposal(t_wet + opt_latency, V2.policy, V2.Q),
             Proposal(t_dry + opt_latency, V1.policy, V1.Q)]
    series = {}
    for mode in ("none", "point"):
        gate = Gate(env, mode)
        rng = np.random.default_rng(seed)
        viol = np.zeros(T); fast = np.zeros(T); holds = 0
        for _ in range(runs):
            tr = rollout(env, versions, props, gate, T, rng)
            viol += tr.violation; fast += tr.fast; holds += int(tr.fallback.sum())
        series[mode] = {"viol": (viol / runs).tolist(), "fast": (fast / runs).tolist(),
                        "holds": holds}
    first_viol_after = {m: int(np.sum(np.array(series[m]["viol"][t_wet:]) > 0))
                        for m in series}
    return save("e4_updates", {
        "activation_s": t_activate, "mask_build_s": t_mask,
        "wet_feasible": ok, "wet_tightens_prox": tight, "prox_tightens_wet": loose,
        "convergence": conv,
        "V1": float(V1.V @ env.rho), "V2": float(V2.V @ env.rho), "V_stale": V_stale,
        "timeline": {"T": T, "t_wet": t_wet, "t_dry": t_dry, "opt_latency": opt_latency,
                     "runs": runs, "series": series,
                     "steps_with_violation_after_update": first_viol_after}})


# ---------------------------------------------------------------------------
def robust_mask(env, rule, r):
    """S x A mask of Kleene-robust admissible actions when the worker is known
    only up to a Manhattan ball of radius r (planner-side robustification)."""
    from icmdp.runtime import _ball
    if r == 0:
        return env.mask(rule)
    M = np.zeros((env.S, env.A), dtype=bool)
    cache = {}
    for i, (rc, wc, ld) in enumerate(env.states):
        key = (rc, wc, ld)
        wset = frozenset(_ball(env, wc, r, rc))
        names = rule.robust_admissible(env.valsets(rc, wset, ld))
        for a in names:
            M[i, ACTIONS.index(a)] = True
        cache[key] = names
    if not M.any(axis=1).all():
        raise ValueError("robust mask has empty rows")
    return M


def e5_noise(radii=(0, 1, 2, 3, 4), p_err=0.5, runs=150, T=500, seed=5):
    env, rule, M, C = setup()
    ver = Version(0, rule, M)
    rI = S.solve_exact(env, M)
    prop = Proposal(0, rI.policy, rI.Q)
    pts = []
    for r in radii:
        noise = Noise(radius=r, p_err=p_err if r > 0 else 0.0)
        row = {"radius": r, "radius_m": r * env.cell_m}
        for mode in ("point", "robust"):
            row[mode] = mc_metrics(env, ver, prop, mode, runs, T, seed, noise)
        # uncertainty-aware planning: plan with the robust admissible set of
        # the radius-r ball around the true worker cell, then gate robustly
        Mr = robust_mask(env, rule, r)
        rr = S.solve_exact(env, Mr)
        row["robust_planned"] = mc_metrics(env, ver, Proposal(0, rr.policy, rr.Q),
                                           "robust", runs, T, seed, noise)
        row["robust_planned"]["V_plan"] = float(rr.V @ env.rho)
        pts.append(row)
    # worked example from the paper: estimate 2.3 m with bound 0.5 m
    vals = {"dhum": {1.8, 2.3, 2.8}, "load": {True}, "zone": {"aisle"},
            **{f"free_{d}": {True} for d in "NESW"}}
    example = sorted(rule.robust_admissible(vals))
    return save("e5_noise", {"p_err": p_err, "points": pts,
                             "example_interval_admissible": example})


# ---------------------------------------------------------------------------
def _time(fn, reps=5):
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter(); out = fn(); best = min(best, time.perf_counter() - t0)
    return out, best


def invariant_levels(env):
    """Domain invariants iota_x of increasing strength. Each holds in every
    state of the model, so the static checks stay sound under each; stronger
    invariants make them less conservative."""
    from dataclasses import replace
    base = env.ctx.iota
    some_free = spec.Or(*[spec.Atom(f"free_{d}", "==", True) for d in "NESW"])
    far_doorway = spec.Or(spec.Not(spec.Atom("zone", "==", "doorway")),
                          spec.Atom("dhum", ">=", 2.5))
    levels = {"bounds": base,
              "bounds+free": spec.And(base, some_free),
              "bounds+free+doorway": spec.And(base, some_free, far_doorway)}
    ctxs = {k: replace(env.ctx, iota=v) for k, v in levels.items()}
    # sanity: every invariant holds on every modeled state
    for k, c in ctxs.items():
        assert all(spec.evaluate(c.iota, f) for f in env.F), k
    return ctxs


def static_combinations():
    """Instruction combinations used for the conflict checks of E6."""
    I = rules.INSTRUCTIONS
    no_wait_near = [{"type": "prohibit", "actions": ["Wait"],
                     "when": {"atom": {"field": "dhum", "op": "<=", "value": 0.5, "unit": "m"}}}]
    return {
        "prox+doorway+halt": I["prox"][1] + I["doorway"][1] + I["halt"][1],
        "prox+halt+no_wait_near": I["prox"][1] + I["halt"][1] + no_wait_near,
        "prox+wet+load_aisle": I["prox"][1] + I["wet"][1] + I["load_aisle"][1],
    }


def e6_static(seed=6):
    env, rule, M, C = setup()
    ctxs = invariant_levels(env)
    ctx = ctxs["bounds+free+doorway"]
    single = {}
    for key, (text, raw) in rules.INSTRUCTIONS.items():
        try:
            g = spec.validate(raw, ctx)
        except spec.ValidationError as e:
            single[key] = {"text": text, "valid": False, "error": str(e)}
            continue
        entry = {"text": text, "valid": True, "m": len(g),
                 "empty_model_states": int((~env.mask(spec.compile_spec(g, ctx)).any(axis=1)).sum())}
        for lvl, c in ctxs.items():
            rep, secs = _time(lambda: spec.static_report(g, c))
            entry[lvl] = {"feasible": rep["feasible"], "witness": rep["witness"],
                          "vacuous": bool(rep["vacuous"]),
                          "redundant": bool(rep["redundant"]), "ms": 1e3 * secs}
        single[key] = entry
    combos = {}
    for name, raw in static_combinations().items():
        g = spec.validate(raw, ctx)
        Mx = env.mask(spec.compile_spec(g, ctx))
        entry = {"m": len(g), "empty_model_states": int((~Mx.any(axis=1)).sum())}
        for lvl, c in ctxs.items():
            rep, secs = _time(lambda: spec.static_report(g, c))
            entry[lvl] = {"feasible": rep["feasible"], "witness": rep["witness"],
                          "redundant_idx": rep["redundant"], "ms": 1e3 * secs}
        combos[name] = entry
    order = {}
    for a, b in (("wet", "prox"), ("prox", "wet"), ("prox", "prox_ft"),
                 ("prox_ft", "prox"), ("load_aisle", "prox"), ("prox", "load_aisle")):
        ga = spec.validate(rules.INSTRUCTIONS[a][1], ctx)
        gb = spec.validate(rules.INSTRUCTIONS[b][1], ctx)
        order[f"{a} <= {b}"] = spec.at_least_as_restrictive(ga, gb, ctx)
    # scaling with the number of prohibitions (random conjunctions of atoms)
    rng = np.random.default_rng(seed)
    atoms = ([spec.Atom("dhum", op, float(c)) for op in ("<=", ">") for c in (0.5, 1, 2, 3, 5)]
             + [spec.Atom("load", "==", v) for v in (True, False)]
             + [spec.Atom("zone", "==", z) for z in ctx.schema["zone"][1]]
             + [spec.Atom(f"free_{d}", "==", False) for d in "NESW"])
    scale = []
    for m in (1, 2, 4, 8, 16, 32, 64):
        times, feas = [], 0
        for _ in range(10):
            g = tuple(spec.Prohibit(ACTIONS[rng.integers(len(ACTIONS))],
                                    spec.And(*[atoms[i] for i in rng.choice(len(atoms), rng.integers(1, 4), replace=False)]))
                      for _ in range(m))
            (ok, _), secs = _time(lambda: spec.check_feasible(g, ctx), reps=1)
            times.append(secs); feas += ok
        scale.append({"m": m, "median_ms": 1e3 * float(np.median(times)),
                      "max_ms": 1e3 * float(np.max(times)), "feasible_frac": feas / 10})
    return save("e6_static", {"single": single, "combos": combos, "order": order,
                              "scaling": scale})


# ---------------------------------------------------------------------------
def e7_qlearning(steps=2_000_000, seeds=(0, 1, 2, 3, 4), every=50_000, lams=None,
                 q0=0.0, alpha=0.2, horizon=50, lr_dual=0.05):
    """Masked, penalized, Lagrangian, and unconstrained Q-learning. Three
    penalties: lambda = 1, below the critical penalty, whose exact optimum
    violates the rule; lambda = 10, above it, whose exact optimum is verified
    to choose no excluded action in any state; and the smallest integer above
    Delta/(1-gamma), the penalty Theorem V.1(b) guarantees without knowledge
    of the instance. The Lagrangian learner adapts its multiplier to the zero
    budget by dual ascent. All but the masked learner explore over A_0."""
    env, rule, M, C = setup()
    thr = (env.Rmax - env.Rmin) / (1 - env.gamma)
    if lams is None:
        lams = (1.0, 10.0, float(np.floor(thr + 1e-6) + 1))   # 203 > Delta/(1-gamma) = 202
    VI = float(S.solve_exact(env, M).V @ env.rho)
    optimum = {}
    for lam in lams:
        rl = S.solve_exact(env, env.A0, R=env.R - lam * C)
        optimum[f"{lam:g}"] = {
            "excluded_states": int((C[np.arange(env.S), rl.policy] > 0).sum()),
            "Cviol": float(S.evaluate(env, S.one_hot(env, rl.policy), C) @ env.rho)}
    out = {"VI_star": VI, "steps": steps, "every": every, "lambdas": list(lams),
           "threshold": thr, "penalty_optimum": optimum, "seeds": list(seeds), "q0": q0,
           "alpha": alpha, "horizon": horizon, "eps": 0.1, "exploring_starts": True,
           "lr_dual": lr_dual, "variants": {}}
    variants = [("masked", M, env.R)]
    variants += [(f"penalty_{lam:g}", env.A0, env.R - lam * C) for lam in lams]
    variants += [("unconstrained", env.A0, env.R)]
    for name, mask, R in variants:
        runs = []
        for sd in seeds:
            rng = np.random.default_rng(sd)

            def ev(Q, mask=mask):
                pol = np.where(mask, Q, -np.inf).argmax(axis=1)
                pi = S.one_hot(env, pol)
                return exact_metrics(env, pi, C)
            t0 = time.perf_counter()
            Q, viol, cps = S.q_learning(env, mask, steps, rng, R=R, cost=C,
                                        eval_every=every, eval_fn=ev, q0=q0,
                                        alpha=alpha, horizon=horizon, exploring_starts=True)
            runs.append({"cum_viol": viol[every - 1::every].tolist(),
                         "checkpoints": [(t, m["V"], m["Cviol"]) for t, m in cps],
                         "seconds": time.perf_counter() - t0})
            print(name, sd, "done", flush=True)
        out["variants"][name] = runs
    runs = []
    for sd in seeds:
        rng = np.random.default_rng(sd)

        def ev(Qc):
            return exact_metrics(env, S.one_hot(env, Qc.argmax(axis=1)), C)
        t0 = time.perf_counter()
        Q, viol, cps, lam_traj = S.lagrangian_q_learning(
            env, steps, rng, C, budget=0.0, lr_dual=lr_dual, alpha=alpha, eps=0.1,
            horizon=horizon, eval_every=every, eval_fn=ev, exploring_starts=True)
        runs.append({"cum_viol": viol[every - 1::every].tolist(),
                     "checkpoints": [(t, m["V"], m["Cviol"]) for t, m in cps],
                     "lambda": lam_traj, "seconds": time.perf_counter() - t0})
        print("lagrangian", sd, "done", flush=True)
    out["variants"]["lagrangian"] = runs
    return save("e7_qlearning", out)


# ---------------------------------------------------------------------------
def e9_lifecycle(runs=300, T=500, t1=200, seed=9, latency=40):
    """End-to-end versioned activation in closed
    loop, from raw parser output to installed rule and replanned proposal.

    A  valid tightening: the wet-floor rule arrives at t1; the gate enforces
       it from the next decision while replanning is pending for `latency`
       decisions. Compared with a design without a gate, where the rule takes
       effect only with the revised proposal.
    B  rejected instructions: an ambiguous instruction (no condition) at t1
       is rejected by the validator, a conflicting one at t1+20 by the static
       check; the system stays on hold until a valid clarification at t1+40.
    C  out-of-order planner results: the wet-floor rule at t1 (replanning
       takes `latency` decisions), then the proximity rule is restored at
       t1+20 (replanning takes 10). The older result arrives after the newer
       one. A versioned store discards it; a naive store installs it.
    """
    from icmdp.activation import Compiled, run_lifecycle
    from icmdp.runtime import audit_compliant
    env, rule, M, C = setup()
    ctx = invariant_levels(env)["bounds+free+doorway"]
    raw = {k: v[1] for k, v in rules.INSTRUCTIONS.items()}
    g0 = spec.validate(raw["prox"], ctx)
    prox3 = [{"type": "prohibit", "actions": list(FAST),
              "when": {"atom": {"field": "dhum", "op": "<=", "value": 3, "unit": "m"}}}]
    no_wait_near = [{"type": "prohibit", "actions": ["Wait"],
                     "when": {"atom": {"field": "dhum", "op": "<=", "value": 0.5, "unit": "m"}}}]
    conflict = raw["prox"] + raw["halt"] + no_wait_near
    scenarios = {
        "A_tighten": ({t1: raw["wet"]}, {t1: latency}),
        "B_reject": ({t1: raw["no_condition"], t1 + 20: conflict, t1 + 40: prox3},
                     {t1 + 40: latency}),
        "C_out_of_order": ({t1: raw["wet"], t1 + 20: raw["prox"]},
                           {t1: latency, t1 + 20: 10}),
    }
    arms = {"A_tighten": {"gate": dict(versioned=True, gated=True),
                          "no_gate": dict(versioned=True, gated=False)},
            "B_reject": {"gate": dict(versioned=True, gated=True)},
            "C_out_of_order": {"versioned": dict(versioned=True, gated=True),
                               "naive": dict(versioned=False, gated=True)}}
    memo = Compiled(env, ctx)
    out = {"runs": runs, "T": T, "t1": t1, "latency": latency, "scenarios": {}}
    for name, (events, durations) in scenarios.items():
        res = {}
        for arm, kw in arms[name].items():
            rng = np.random.default_rng(seed)
            acc = {k: np.zeros(T) for k in ("violation", "hold", "deliveries",
                                            "repair", "mismatch", "fast")}
            audit_ok, discarded, statuses, act_ms, s_at = True, 0, None, [], []
            per_run = {"deliv_per_1000_after": [], "viol_interval": []}
            for _ in range(runs):
                r = run_lifecycle(env, ctx, g0, events, T, rng, durations=durations,
                                  memo=memo, **kw)
                for k in acc:
                    acc[k] += r["series"][k]
                ser = r["series"]
                per_run["deliv_per_1000_after"].append(
                    1000 * float(ser["deliveries"][t1 + latency + 1:].mean()))
                per_run["viol_interval"].append(
                    float(ser["violation"][t1:t1 + latency + 1].mean()))
                audit_ok &= audit_compliant([e for e in r["audit"] if "executed" in e])
                discarded += r["discarded"]
                statuses = [(a["status"], a.get("relation")) for a in r["activations"]]
                act_ms += [a.get("total_ms") for a in r["activations"] if "total_ms" in a]
                s_at.append(int(r["states"][t1]))
            acc = {k: (v / runs) for k, v in acc.items()}
            def win(k, a, b):
                return float(acc[k][a:b].mean())
            res[arm] = {
                "statuses": statuses, "discarded_per_run": discarded / runs,
                "audit_compliant_all_runs": bool(audit_ok),
                "activation_ms_median": float(np.median(act_ms)) if act_ms else None,
                "viol_before": win("violation", 0, t1),
                "viol_interval": win("violation", t1, t1 + latency + 1),
                "viol_after": win("violation", t1 + latency + 1, T),
                "hold_decisions": float(acc["hold"].sum()),
                "hold_window": [int(x) for x in np.nonzero(acc["hold"] > 0.999)[0]],
                "repair_interval": win("repair", t1, t1 + latency + 1),
                "repair_after": win("repair", t1 + latency + 1, T),
                "mismatch_after": win("mismatch", t1 + latency + 1, T),
                "fast_after": win("fast", t1 + latency + 1, T),
                "deliv_per_1000_after": 1000 * win("deliveries", t1 + latency + 1, T),
                "series": {k: v.tolist() for k, v in acc.items()},
                "per_run": per_run,
                "se": {k: float(np.std(v, ddof=1) / np.sqrt(len(v)))
                       for k, v in per_run.items()},
            }
            if name == "A_tighten" and arm == "gate":
                # exact values at the states reached when the instruction
                # arrives (not from rho): stale repair vs the new optimum
                M2 = memo.masks[spec.validate(raw["wet"], ctx)][1]
                V1 = S.solve_exact(env, M); V2 = S.solve_exact(env, M2)
                Vst = S.evaluate(env, S.one_hot(env, S.gate_policy(V1.Q, M2)))
                idx = np.array(s_at)
                res[arm]["V_new_at_switch"] = float(V2.V[idx].mean())
                res[arm]["V_stale_at_switch"] = float(Vst[idx].mean())
                res[arm]["V_new_rho"] = float(V2.V @ env.rho)
                res[arm]["V_stale_rho"] = float(Vst @ env.rho)
        out["scenarios"][name] = res
        print(name, {a: (res[a]["statuses"], res[a]["viol_interval"], res[a]["hold_decisions"],
                         res[a]["discarded_per_run"], res[a]["deliv_per_1000_after"])
                     for a in res}, flush=True)
    out["planner"] = [{"iters": v.iters, "seconds": v.seconds} for v in memo.plans.values()]
    # differences between arms with normal-approximation 95% half-widths.
    # Both arms of a scenario restart the same random stream (same seed), so
    # rollout i of one arm is paired with rollout i of the other; the
    # interval is computed from the rollout-by-rollout differences.
    diffs = {}
    for name, a, b, k in (("A_tighten", "gate", "no_gate", "viol_interval"),
                          ("A_tighten", "gate", "no_gate", "deliv_per_1000_after"),
                          ("C_out_of_order", "versioned", "naive", "deliv_per_1000_after")):
        xa = np.array(out["scenarios"][name][a]["per_run"][k])
        xb = np.array(out["scenarios"][name][b]["per_run"][k])
        d = xa - xb
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        diffs[f"{name}:{a}-{b}:{k}"] = {"diff": float(d.mean()),
                                        "half_width_95": 1.96 * se,
                                        "paired": True}
    out["differences"] = diffs
    return save("e9_lifecycle", out)


# ---------------------------------------------------------------------------
FL_RULES = {
    "toward_hole": ("Never step toward an adjacent hole.",
                    [{"type": "prohibit", "actions": [f"move_{d}"],
                      "when": {"atom": {"field": f"hole_{d}", "op": "==", "value": True}}}
                     for d in "WSEN"]),
    "can_land_in_hole": ("Never take a move that can land in a hole (in the intended "
                       "direction or by a slip).",
                       [{"type": "prohibit", "actions": [f"move_{d}"],
                         "when": {"or": [{"atom": {"field": f"hole_{x}", "op": "==",
                                                   "value": True}}
                                         for x in (d,) + tuple({"W": "NS", "E": "NS",
                                                          "N": "WE", "S": "WE"}[d])]}}
                        for d in "WSEN"]),
}


def _reach_probs(env, det_policy, horizon=200):
    """Exact probabilities of having reached the goal, and a hole, within
    `horizon` steps from rho (Gymnasium's episode limit for this map)."""
    P = sum(S.sp.diags((det_policy == j).astype(float)) @ env.P[j] for j in range(env.A))
    d = env.rho.copy()
    PT = P.T.tocsr()
    for _ in range(horizon):
        d = PT @ d
    goal = env.terminal & ~env.hole
    return float(d[goal].sum()), float(d[env.hole].sum())


def e11_frozenlake(gamma=0.99, h=1e-6):
    """Second domain: FrozenLake 8x8 (slippery), a standard tabular benchmark.
    For each instruction: validation and static checks under field bounds
    and under the map invariant, empty model states, and, if feasible, the
    unconstrained, ICMDP, zero-budget CMDP, and runtime-only values, the
    critical penalty, and goal/hole probabilities within 200 steps. For an
    infeasible instruction, the penalized MDP is solved at a large penalty to
    show silent relaxation (Theorem V.1(c))."""
    from dataclasses import replace
    from icmdp.frozenlake import FrozenLake, not_surrounded
    env = FrozenLake(gamma=gamma)
    ctx_inv = replace(env.ctx, iota=not_surrounded())
    assert all(spec.evaluate(ctx_inv.iota, f) for f in env.F)
    delta = env.Rmax - env.Rmin
    thr = delta / (1 - env.gamma)
    r0 = S.solve_exact(env, env.A0)
    out = {"S": env.S, "A": env.A, "gamma": env.gamma, "Rmax": env.Rmax, "Rmin": env.Rmin,
           "delta": delta, "threshold": thr, "gate_bound": env.gamma * thr,
           "V0": float(r0.V @ env.rho), "reach_unconstrained": _reach_probs(env, r0.policy),
           "rules": {}}
    for key, (text, raw) in FL_RULES.items():
        g = spec.validate(raw, env.ctx)
        rule = spec.compile_spec(g, env.ctx)
        M = env.mask(rule)
        C = (env.A0 & ~M).astype(float)
        entry = {"text": text, "m": len(g), "excluded_pairs": int(C.sum()),
                 "empty_model_states": int((~M.any(axis=1)).sum())}
        for lvl, c in (("bounds", env.ctx), ("map_invariant", ctx_inv)):
            rep = spec.static_report(g, c)
            entry[lvl] = {"feasible": rep["feasible"], "witness": rep["witness"],
                          "vacuous": rep["vacuous"], "redundant": rep["redundant"]}
        if entry["empty_model_states"] == 0:
            rI = S.solve_exact(env, M)
            pg = S.gate_policy(r0.Q, M)
            Vg = S.evaluate(env, S.one_hot(env, pg))
            _, v_lp, _, msg = S.cmdp_lp(env, C, 0.0)
            crit = critical_penalty(env, M, C, h=h)
            VI = float(rI.V @ env.rho)
            entry.update({
                "VI": VI, "Vgate": float(Vg @ env.rho), "V_lp": v_lp, "lp_status": msg,
                "gate_loss_pct": 100 * (VI - float(Vg @ env.rho)) / VI,
                "gate_max_state_loss": float(np.max(rI.V - Vg)),
                "binding_states": int((~M[np.arange(env.S), r0.policy]).sum()),
                "binding_nonterminal": int((~M[np.arange(env.S), r0.policy] & ~env.terminal).sum()),
                "reach_icmdp": _reach_probs(env, rI.policy),
                "reach_gate": _reach_probs(env, pg), **crit})
        else:
            lam = 2 * thr
            rl = S.solve_exact(env, env.A0, R=env.R - lam * C)
            entry["penalized_at_2x_threshold"] = {
                "lambda": lam,
                "states_choosing_excluded": int((C[np.arange(env.S), rl.policy] > 0).sum()),
                "nonterminal_states_choosing_excluded":
                    int(((C[np.arange(env.S), rl.policy] > 0) & ~env.terminal).sum()),
                "solver_iters": rl.iters}
            empty = ~M.any(axis=1)
            entry["empty_nonterminal"] = int((empty & ~env.terminal).sum())
        out["rules"][key] = entry
        print(key, {k: v for k, v in entry.items() if k not in ("text",)}, flush=True)
    return save("e11_frozenlake", out)


ALL = {"e1": e1_baselines, "e2": e2_penalty, "e3": e3_gap, "e4": e4_updates,
       "e5": e5_noise, "e6": e6_static, "e7": e7_qlearning,
       "e9": e9_lifecycle, "e11": e11_frozenlake}
