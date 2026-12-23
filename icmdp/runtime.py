"""Runtime admissibility gate and closed-loop rollouts with
perception noise and versioned rule updates."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .solvers import TIE_TOL
from .warehouse import ACTIONS


@dataclass
class Version:
    """An activated rule version: compiled rule plus its S x A mask."""
    start: int
    rule: object
    mask: np.ndarray


@dataclass
class Proposal:
    """A proposal policy that becomes available at time `start`."""
    start: int
    policy: np.ndarray     # deterministic action index per state
    Q: np.ndarray          # action values used to repair rejected proposals


@dataclass
class Noise:
    """Perception of the worker position. With probability p_err the point
    estimate is displaced to another worker cell within `radius` (Manhattan)
    of the true cell; the certified set is the ball of that radius around the
    estimate, so Assumption A1' holds by construction."""
    radius: int = 0
    p_err: float = 0.0


@dataclass
class Trace:
    reward: np.ndarray
    violation: np.ndarray
    fast: np.ndarray
    fallback: np.ndarray
    overridden: np.ndarray
    blocked: np.ndarray
    deliveries: np.ndarray
    audit: list = field(default_factory=list)

    def discounted_return(self, gamma):
        return float(np.sum(self.reward * gamma ** np.arange(len(self.reward))))


class Unevaluable(Exception):
    """A rule condition refers to a field the state estimate does not
    provide; the gate falls back instead of guessing (Algorithm 2)."""


class Gate:
    """Runtime gate. mode: 'none' (proposal executed as is), 'point' (gate on
    the point estimate, i.e. assumes A1), or 'robust' (Kleene evaluation on
    the certified set)."""

    def __init__(self, env, mode="robust"):
        self.env, self.mode = env, mode
        self._cache = {}
        self.wait = ACTIONS.index("Wait")

    def admissible(self, version, rc, wset, ld, s_hat):
        """Certified admissible set. The robust cache is keyed by the
        rule's validated specification (immutable, and with the grounding
        context it determines the set), not by object identity, which Python
        may reuse after an older version object is released. Raises
        Unevaluable if a condition refers to a field the state estimate does
        not provide."""
        if self.mode == "point":
            return np.nonzero(version.mask[s_hat])[0]
        # the current estimate must provide every field the conditions use,
        # checked at every decision, before any cached set is reused
        vals = self.env.valsets(rc, wset, ld)
        missing = self._fields(version.rule) - vals.keys()
        if missing:
            raise Unevaluable(f"missing fields {sorted(missing)}")
        key = (version.rule.spec, rc, wset, ld)
        if key not in self._cache:
            names = version.rule.robust_admissible(vals)
            self._cache[key] = np.array(sorted(ACTIONS.index(a) for a in names), dtype=int)
        return self._cache[key]

    def _fields(self, rule):
        """Fields used by the availability and prohibition conditions."""
        key = ("fields", rule.spec)
        if key not in self._cache:
            from .spec import fields_of
            fs = set()
            for a in rule.ctx.actions:
                fs |= fields_of(rule.ctx.alpha[a]) | fields_of(rule.phi[a])
            self._cache[key] = frozenset(fs)
        return self._cache[key]

    def __call__(self, version, proposal, rc, wset, ld, s_hat):
        """Gate decision (Algorithm 2). Returns (action index or None,
        admissible set, reason) with reason in {"pass", "repair",
        "hold_empty", "fallback_unevaluable", "fallback_invalid", "ungated"}.
        Action None means the gate executes no modeled action and hands
        control to the external hold or fallback: when the admissible set is
        empty (even if some action such as Wait would be physically
        available), when a condition cannot be evaluated, and when the
        proposal or its action values are missing or invalid."""
        if self.mode == "none":
            return int(proposal.policy[s_hat]), None, "ungated"
        try:
            adm = self.admissible(version, rc, wset, ld, s_hat)
        except Unevaluable:
            return None, None, "fallback_unevaluable"
        if len(adm) == 0:
            return None, adm, "hold_empty"
        # As in Algorithm 2, the proposal and its values are both checked
        # before either branch: a planner output with invalid values is
        # treated as invalid even when its proposed action would pass.
        mu = _proposed_action(proposal, s_hat, self.env.A)
        q = _scores(proposal, s_hat, adm)
        if mu is None or q is None:
            return None, adm, "fallback_invalid"
        if mu in adm:
            return mu, adm, "pass"
        # best repair score; ties (TIE_TOL) to the lowest action index, as in
        # solvers.gate_policy (adm is sorted)
        i = int(np.flatnonzero(q >= q.max() - TIE_TOL)[0])
        return int(adm[i]), adm, "repair"


def _proposed_action(proposal, s_hat, n_actions):
    """The proposal's action at s_hat, or None if the proposal is missing or
    the entry is not a valid action index."""
    try:
        mu = proposal.policy[s_hat]
    except (AttributeError, IndexError, TypeError):
        return None
    if isinstance(mu, (bool, np.bool_)) or not np.issubdtype(type(mu), np.integer):
        return None
    mu = int(mu)
    return mu if 0 <= mu < n_actions else None


def _scores(proposal, s_hat, adm):
    """Repair scores of the admissible actions, or None if any is missing,
    NaN, or infinite (repair would then not be well defined)."""
    try:
        q = np.asarray(proposal.Q[s_hat, adm], dtype=float)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None
    return q if q.shape == (len(adm),) and np.all(np.isfinite(q)) else None


def _ball(env, center, radius, exclude):
    out = [w for w in env.wcells
           if abs(w[0] - center[0]) + abs(w[1] - center[1]) <= radius and w != exclude]
    return out


def perceive(env, rc, wc, noise: Noise, rng):
    """Returns (point estimate of worker cell, certified set as frozenset)."""
    w_hat = wc
    if noise.radius > 0 and rng.random() < noise.p_err:
        cands = [w for w in _ball(env, wc, noise.radius, rc) if w != wc]
        if cands:
            w_hat = cands[rng.integers(len(cands))]
    wset = frozenset(_ball(env, w_hat, noise.radius, rc)) if noise.radius > 0 \
        else frozenset([w_hat])
    assert wc in wset
    return w_hat, wset


def rollout(env, versions, proposals, gate: Gate, T, rng, noise=Noise(),
            s0=None, audit=False) -> Trace:
    """Closed-loop execution for T decisions. `versions` and `proposals` are
    lists sorted by start time; at time t the latest started one is active.
    Violations are counted against the rule version active at t. If the gate
    finds no admissible action, the episode ends in the external hold: no
    modeled action is executed and later entries of the trace stay zero."""
    s = env.sample_start(rng) if s0 is None else s0
    out = {k: np.zeros(T) for k in ("reward", "violation", "fast", "fallback",
                                    "overridden", "blocked", "deliveries")}
    log = []
    vi = pi = 0
    place = ACTIONS.index("Place")
    for t in range(T):
        while vi + 1 < len(versions) and versions[vi + 1].start <= t:
            vi += 1
        while pi + 1 < len(proposals) and proposals[pi + 1].start <= t:
            pi += 1
        ver, prop = versions[vi], proposals[pi]
        rc, wc, ld = env.states[s]
        w_hat, wset = perceive(env, rc, wc, noise, rng)
        s_hat = env.index[(rc, w_hat, ld)]
        proposed = _proposed_action(prop, s_hat, env.A)
        a, adm, reason = gate(ver, prop, rc, wset, ld, s_hat)
        executed = a
        if a is not None and not env.A0[s, a]:
            # The gate's estimate admitted a move into the true worker cell.
            # The robot's controller substitutes Wait, but only if Wait passes
            # the active gate on the same information; otherwise it holds.
            out["blocked"][t] = 1
            if adm is None or gate.wait in adm:
                executed, reason = gate.wait, reason + "+blocked_wait"
            else:
                executed, reason = None, "hold_blocked"
        if audit:
            log.append(audit_record(t, vi, pi, sorted(wset), adm, proposed, a,
                                    executed, reason))
        if executed is None:                 # external hold: stop the episode
            out["fallback"][t] = 1.0
            out["overridden"][t] = 1.0
            break
        out["violation"][t] = float(not ver.mask[s, executed])
        out["fast"][t] = float(env.fast_mask[executed])
        out["overridden"][t] = float(reason.startswith("repair"))
        out["reward"][t] = env.R[s, executed]
        out["deliveries"][t] = float(executed == place)
        s = env.sample_next(s, executed, rng)
    return Trace(**out, audit=log)


def audit_record(t, version, proposal_version, wset, adm, proposed, gate_out,
                 executed, reason):
    """One audit entry. The proposal, the gate's
    output, and the action actually executed are kept separately, so the
    executed trajectory and its compliance can be reconstructed from the
    trace alone."""
    return {"t": t, "version": version, "proposal_version": proposal_version,
            "estimate": wset,
            "admissible": None if adm is None else [int(x) for x in adm],
            "proposed": proposed, "gate_output": gate_out, "executed": executed,
            "reason": reason}


def audit_compliant(log) -> bool:
    """Compliance with the compiled rule, verified from the audit trace alone:
    every executed action lies in the admissible set the gate recorded.

    A decision that executed an action without a recorded admissible set (no
    gate) cannot be verified from the trace, so the check fails for it."""
    return all(r["executed"] is None
               or (r["admissible"] is not None and r["executed"] in r["admissible"])
               for r in log)
