"""Numerical check of the paper's formal statements on the warehouse
instance, state by state rather than only from the start distribution.

    python check_theory.py

Every check prints one line starting with OK or FAIL and the exit code is the
number of failures. Takes about a minute.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import experiments as E  # noqa: E402
from icmdp import rules, spec  # noqa: E402
from icmdp import solvers as S  # noqa: E402

failures = 0


def check(cond, *msg):
    global failures
    failures += not cond
    print("OK  " if cond else "FAIL", *msg)


def excluded_states(env, policy, C):
    return int((C[np.arange(env.S), policy] > 0).sum())


env, rule, M, C = E.setup()
g, D = env.gamma, env.Rmax - env.Rmin
gate_bound = g * D / (1 - g)
r0, rI = S.solve_exact(env, env.A0), S.solve_exact(env, M)
print(f"Delta = {D:.2f}, gamma = {g}, worst-case gate loss = {gate_bound:.1f}")

# Critical penalty: above lambda* the penalized optimum is the ICMDP optimum,
# below it the optimum takes an excluded action somewhere.
lam = E.critical_penalty(env, M, C)["lambda_critical"]
above = S.solve_exact(env, env.A0, R=env.R - (lam + 1e-4) * C)
below = S.solve_exact(env, env.A0, R=env.R - 0.5 * lam * C)
check(excluded_states(env, above.policy, C) == 0 and np.max(np.abs(above.V - rI.V)) < 1e-8,
      f"critical penalty: lambda* = {lam:.4f}; just above it the optimum is admissible "
      "and equals V_I*")
check(excluded_states(env, below.policy, C) > 0 and (below.V >= rI.V - 1e-9).all(),
      f"critical penalty: at lambda*/2 the optimum takes excluded actions in "
      f"{excluded_states(env, below.policy, C)} states")
check(lam <= D / (1 - g), f"penalty worst case: lambda* <= Delta/(1-gamma) = {D / (1 - g):.1f}")

# Zero-budget CMDP and full-support policies.
_, v_lp, _, _ = S.cmdp_lp(env, C, 0.0)
check(abs(v_lp - rI.V @ env.rho) < 1e-8, f"zero-budget CMDP: LP value {v_lp:.6f} equals V_I*(rho)")
uniform = env.A0 / env.A0.sum(1, keepdims=True)
cost = S.evaluate(env, uniform, C) @ env.rho
check(cost > 0, f"full support: uniform policy has discounted violation cost {cost:.3f} > 0")

# Runtime-only gate: admissible, never better than V_I*, loss within the bound.
pg = S.gate_policy(r0.Q, M)
Vg = S.evaluate(env, S.one_hot(env, pg))
check((Vg <= rI.V + 1e-9).all(), "runtime gate: V_gate <= V_I* in every state")
check((rI.V - Vg).max() <= gate_bound,
      f"runtime gate: largest state loss {(rI.V - Vg).max():.3f} <= {gate_bound:.1f}")
check((rI.V <= r0.Q[np.arange(env.S), pg] + 1e-9).all(),
      "runtime gate, proof step: V_I*(s) <= Q0*(s, a_gate) in every state")
# Ties: the gate's choice must not depend on rounding in the values, and the
# theorem holds for every choice among tied actions.
rng = np.random.default_rng(0)
noisy = r0.Q + rng.uniform(-1e-12, 1e-12, r0.Q.shape)
check((S.gate_policy(noisy, M) == pg).all(),
      "runtime gate, ties: perturbing the values by 1e-12 does not change any choice")
Vb, Vw, n_ties = S.gate_tie_range(env, r0.Q, M)
check((Vw <= Vg + 1e-9).all() and (Vg <= Vb + 1e-9).all() and (Vb <= rI.V + 1e-9).all(),
      f"runtime gate, ties: worst <= lowest-index <= best tie choice <= V_I* in every "
      f"state ({n_ties} states with ties)")
check((rI.V - Vw).max() <= gate_bound,
      f"runtime gate, worst tie choice: largest state loss {(rI.V - Vw).max():.3f} "
      f"<= {gate_bound:.1f}")
for p in (0.0, 0.5, 0.98):
    env_p, _, M_p, _ = E.setup(p_stay=p)
    a, b = S.solve_exact(env_p, env_p.A0), S.solve_exact(env_p, M_p)
    vg = S.evaluate(env_p, S.one_hot(env_p, S.gate_policy(a.Q, M_p)))
    check((b.V - vg).max() <= gate_bound and (vg <= b.V + 1e-9).all(),
          f"runtime gate, p_stay = {p}: largest state loss {(b.V - vg).max():.3f}")

# Static order and monotonicity: the wet-floor rule is certified as a
# tightening of the proximity rule.
ctx = E.invariant_levels(env)["bounds+free+doorway"]


def mask_of(key):
    g_ = spec.validate(rules.INSTRUCTIONS[key][1], ctx)
    return env.mask(spec.compile_spec(g_, ctx))


Mw, Mp, Mft = mask_of("wet"), mask_of("prox"), mask_of("prox_ft")
check((Mw <= Mp).all(), "static order: wet <= prox, and A_wet is inside A_prox in every state")
check((Mp <= Mft).all() and (Mp != Mft).any(),
      "static order: 'within 2 m' is strictly tighter than 'closer than 6.5 ft' on the model")
Vw = S.solve_exact(env, Mw)
check((Vw.V <= rI.V + 1e-9).all(), "monotonicity: V*_wet <= V*_prox in every state")
check(Mp[np.arange(env.S), Vw.policy].all(),
      "loosening: the wet-floor policy is never overridden under the proximity rule")

# Warm-started value iteration after tightening.
gap0 = np.max(np.abs(rI.V - Vw.V))
for k in (5, 20, 60):
    r = S.value_iteration(env, Mw, V0=rI.V, eps=0, max_iter=k)
    V_greedy = S.evaluate(env, S.one_hot(env, r.policy))
    # one-sided error after a tightening: no factor 2 (Theorem VI.3(c))
    bound = g ** (k + 1) * gap0 / (1 - g)
    check((V_greedy >= Vw.V - bound - 1e-9).all() and (r.V >= Vw.V - 1e-9).all(),
          f"warm start, k = {k}: greedy loss {np.max(Vw.V - V_greedy):.2e} <= {bound:.2e}, "
          "V_k >= V*_new")

# Stale repair after tightening.
a_stale = S.gate_policy(rI.Q, Mw)
V_stale = S.evaluate(env, S.one_hot(env, a_stale))
check((Vw.V - V_stale).max() <= gate_bound,
      f"stale repair: largest state loss {(Vw.V - V_stale).max():.3f} <= {gate_bound:.1f}")
check((Vw.V <= rI.Q[np.arange(env.S), a_stale] + 1e-9).all(),
      "stale repair, proof step: V*_new(s) <= Q*_old(s, a_stale) in every state")

# Static checks against the model: every combination with an empty admissible
# set in the model is flagged.
for name, raw in E.static_combinations().items():
    g_ = spec.validate(raw, ctx)
    empty = int((~env.mask(spec.compile_spec(g_, ctx)).any(axis=1)).sum())
    feasible, _ = spec.check_feasible(g_, ctx)
    check(empty == 0 or not feasible,
          f"static checks, soundness: {name}: {empty} empty states, flagged = {not feasible}")

# Implementation contract of the gate (Algorithm 2) and the solver scores.
from icmdp.runtime import Gate, Proposal, Version  # noqa: E402

check(np.isfinite(rI.Q[env.A0]).all() and np.isneginf(rI.Q[~env.A0]).all(),
      "solver scores: Q is finite on every baseline-available pair, also those the rule "
      "excludes, and -inf only on unavailable pairs")
check((rI.policy == np.where(M, rI.Q, -np.inf).argmax(axis=1)).all(),
      "solver policy: greedy over the admissible sets only")
gate = Gate(env, "point")
ver = Version(0, rule, M)
s_ex = int(np.nonzero((~M[np.arange(env.S), r0.policy]))[0][0])   # proposal excluded here
rc, wc, ld = env.states[s_ex]
ws = frozenset([wc])
good = Proposal(0, r0.policy, r0.Q)
a, adm, why = gate(ver, good, rc, ws, ld, s_ex)
check(why == "repair" and a in adm and M[s_ex, a], "gate: excluded proposal is repaired "
      "to an admissible action")
agree = True
for s in np.nonzero(~M[np.arange(env.S), r0.policy])[0]:
    rc_, wc_, ld_ = env.states[s]
    a_, _, _ = gate(ver, good, rc_, frozenset([wc_]), ld_, int(s))
    agree &= a_ == pg[s]
check(agree, "gate: every repair equals the runtime-only gate's choice, ties included")
nan_q = r0.Q.copy(); nan_q[s_ex, :] = np.nan
cases = {"missing proposal": None,
         "proposal without values": Proposal(0, r0.policy, None),
         "out-of-range action": Proposal(0, np.full(env.S, env.A + 3), r0.Q),
         "NaN repair scores": Proposal(0, r0.policy, nan_q)}
for name, prop in cases.items():
    a, adm, why = gate(ver, prop, rc, ws, ld, s_ex)
    check(a is None and why == "fallback_invalid", f"gate fallback: {name} -> no modeled "
          "action, fallback invoked")
# a proposal that would pass, but whose action values are missing: Algorithm 2
# checks the values before either branch, so this also falls back
s_ok = int(np.nonzero(M[np.arange(env.S), r0.policy])[0][0])
rc2, wc2, ld2 = env.states[s_ok]
a, adm, why = gate(ver, Proposal(0, r0.policy, None), rc2, frozenset([wc2]), ld2, s_ok)
check(a is None and why == "fallback_invalid", "gate fallback: admissible proposal without "
      "values -> fallback, as in Algorithm 2")

# Robust gate across a rule replacement: version objects are short-lived
# (the lifecycle creates one per decision), so a released object's id can be
# reused; the gate must still use the rule now in force.
rule_w = spec.compile_spec(spec.validate(rules.INSTRUCTIONS["wet"][1], env.ctx), env.ctx, 1)
Mw_ = env.mask(rule_w)
rg = Gate(env, "robust")
s_far = next(i for i, (rc_, wc_, ld_) in enumerate(env.states)
             if M[i].any() and (M[i] & env.fast_mask).any())   # fast admissible under prox
rcf, wcf, ldf = env.states[s_far]
fast_a = int(np.nonzero(M[s_far] & env.fast_mask)[0][0])
prop_fast = Proposal(0, np.full(env.S, fast_a), r0.Q)
stale_ids = []
ok_all = True
for _ in range(200):
    v_old = Version(0, rule, M)
    a1, _, _ = rg(v_old, prop_fast, rcf, frozenset([wcf]), ldf, s_far)
    stale_ids.append(id(v_old))
    del v_old
    v_new = Version(1, rule_w, Mw_)
    a2, adm2, why2 = rg(v_new, prop_fast, rcf, frozenset([wcf]), ldf, s_far)
    ok_all &= (a1 == fast_a) and (a2 is not None) and (not env.fast_mask[a2]) and why2 == "repair"
    del v_new
check(ok_all, "robust gate across rule replacement: a fast proposal passes under the "
      "proximity rule and is repaired under the wet-floor rule, with version objects "
      f"released and recreated 200 times (ids reused: {len(stale_ids) - len(set(stale_ids))})")


# A condition over a field the estimate does not provide: fallback, no guess.
class _NoDistance:
    def __init__(self, env):
        self._env, self.drop = env, True

    def __getattr__(self, name):
        return getattr(self._env, name)

    def valsets(self, rc, wset, ld):
        v = self._env.valsets(rc, wset, ld)
        if self.drop:
            v.pop("dhum")
        return v


a, adm, why = Gate(_NoDistance(env), "robust")(Version(0, rule, M), good, rc, ws, ld, s_ex)
check(a is None and why == "fallback_unevaluable", "gate fallback: a rule condition over a "
      "missing field -> no modeled action, fallback invoked")
# the same check must hold when the admissible set for that key is already cached
src = _NoDistance(env)
src.drop = False
warm = Gate(src, "robust")
a1, _, why1 = warm(Version(0, rule, M), good, rc, ws, ld, s_ex)
src.drop = True
a2, _, why2 = warm(Version(0, rule, M), good, rc, ws, ld, s_ex)
check(a1 is not None and a2 is None and why2 == "fallback_unevaluable",
      "gate fallback: missing field after the set was cached -> fallback, not a cached answer")

sys.exit(failures)
