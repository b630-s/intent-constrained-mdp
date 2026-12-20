"""Versioned intent activation end to end: the activation algorithm and

update protocol of the paper.
Its raw parser output goes through the real validator, compiler, static
checks, current-state check and tightening/loosening classification; an
accepted rule is installed atomically as a new version, a rejected one leaves
the system on hold with the previous version archived. Replanning runs as a
version-tagged job: its result is installed only if its version is still the
active one (a "naive" store installs whatever result arrives last).

Time is counted in decisions. Activation (validation through installation)
is measured in wall-clock time and is far below one decision period, so the
hold lasts the decision at which the instruction arrives; the LLM call is not
simulated. Planner jobs are real value-iteration runs whose results are
delivered after a set number of decisions, standing in for a planner on a
larger model (on this model value iteration takes about 0.1 s).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import solvers as S
from . import spec
from .runtime import (Gate, Noise, Proposal, Version, _proposed_action, audit_record,
                      perceive)
from .warehouse import ACTIONS


@dataclass
class RuleVersion:
    id: int
    spec: tuple
    rule: object
    mask: np.ndarray
    activated_at: int
    relation: str = "initial"      # tightening / loosening / both / neither


@dataclass
class RuleStore:
    """Active-rule store: a list of versions, the active one, and the hold
    flag. install() is the only writer and swaps the active version in one
    step (atomic activation, Assumption A5)."""
    versions: list = field(default_factory=list)
    active: int = -1
    hold: bool = False

    def install(self, v: RuleVersion):
        self.versions.append(v)
        self.active = len(self.versions) - 1

    @property
    def current(self) -> RuleVersion:
        return self.versions[self.active]


class Compiled:
    """Memo of compiled rules, masks and plans, keyed by specification, so
    repeated rollouts do not repeat identical computations. The first call
    of each key runs and times the real computation."""

    def __init__(self, env, ctx):
        self.env, self.ctx = env, ctx
        self.masks, self.plans = {}, {}

    def mask(self, g, version):
        if g not in self.masks:
            rule = spec.compile_spec(g, self.ctx, version)
            self.masks[g] = (rule, self.env.mask(rule))
        return self.masks[g]

    def plan(self, g_new, mask, g_from, V0):
        key = (g_new, g_from)
        if key not in self.plans:
            r = S.value_iteration(self.env, mask, V0=V0, eps=1e-6)
            self.plans[key] = r
        return self.plans[key]


def activate(env, store: RuleStore, memo: Compiled, raw, s: int, t: int) -> dict:
    """Activation from the parser output onward. Returns a record with the
    outcome and the wall-clock time of each stage."""
    ctx = memo.ctx
    rec = {"t": t, "status": None, "stages_ms": {}}
    t0 = time.perf_counter()
    try:
        g = spec.validate(raw, ctx)
    except spec.ValidationError as e:
        rec.update(status="rejected_validation", reason=str(e))
        rec["stages_ms"]["validate"] = 1e3 * (time.perf_counter() - t0)
        return rec
    t1 = time.perf_counter(); rec["stages_ms"]["validate"] = 1e3 * (t1 - t0)
    feasible, witness = spec.check_feasible(g, ctx)
    vac = [j for j in range(len(g)) if spec.vacuous(g, ctx, j)]
    t2 = time.perf_counter(); rec["stages_ms"]["static"] = 1e3 * (t2 - t1)
    if not feasible:
        rec.update(status="rejected_conflict", witness=witness)
        return rec
    rule, mask = memo.mask(g, len(store.versions))
    t3 = time.perf_counter(); rec["stages_ms"]["compile_mask"] = 1e3 * (t3 - t2)
    if not mask[s].any():
        rec.update(status="rejected_current_state")
        return rec
    old = store.current.spec
    tight = spec.at_least_as_restrictive(g, old, ctx)
    loose = spec.at_least_as_restrictive(old, g, ctx)
    relation = {(True, True): "both", (True, False): "tightening",
                (False, True): "loosening", (False, False): "neither"}[(tight, loose)]
    t4 = time.perf_counter(); rec["stages_ms"]["classify"] = 1e3 * (t4 - t3)
    store.install(RuleVersion(len(store.versions), g, rule, mask, t, relation))
    rec["stages_ms"]["install"] = 1e3 * (time.perf_counter() - t4)
    rec.update(status="activated", version=store.active, relation=relation,
               vacuous=vac, total_ms=1e3 * (time.perf_counter() - t0))
    return rec


@dataclass
class Job:
    version: int
    ready_at: int
    result: object


def run_lifecycle(env, ctx, g0, events, T, rng, *, durations, versioned=True,
                  gated=True, noise=Noise(), memo=None, s0=None):
    """Closed-loop run with instructions arriving during execution.

    events: {t: raw parser output}. durations: {t: planner-job length in
    decisions} for the instruction arriving at t. versioned=False installs
    every planner result when it arrives, whatever its version. gated=False
    executes proposals without the runtime gate (the rule then takes effect
    only when the revised proposal arrives)."""
    memo = memo or Compiled(env, ctx)
    store = RuleStore()
    rule0, M0 = memo.mask(g0, 0)
    store.install(RuleVersion(0, g0, rule0, M0, 0))
    r0 = memo.plan(g0, M0, None, None)
    prop = Proposal(0, r0.policy, r0.Q)
    prop_version, prop_V = 0, r0.V
    gate = Gate(env, "point" if gated else "none")
    s = env.sample_start(rng) if s0 is None else s0
    jobs, log, activations = [], [], []
    out = {k: np.zeros(T) for k in ("violation", "hold", "deliveries", "repair",
                                    "mismatch", "fast")}
    states = np.zeros(T, dtype=int)
    discarded = 0
    wait, place = ACTIONS.index("Wait"), ACTIONS.index("Place")
    for t in range(T):
        states[t] = s
        holding = False
        if t in events:
            store.hold = True                       # instruction channel: hold
            rec = activate(env, store, memo, events[t], s, t)
            activations.append(rec)
            holding = True                          # this decision is the hold
            if rec["status"] == "activated":
                store.hold = False                  # leave hold after install
                v = store.current
                res = memo.plan(v.spec, v.mask, prop_spec(store, prop_version), prop_V)
                jobs.append(Job(v.id, t + durations[t], res))
        for j in [j for j in jobs if j.ready_at <= t]:
            jobs.remove(j)
            if versioned and j.version != store.active:
                discarded += 1
                log.append({"t": t, "event": "discard_result", "job_version": j.version,
                            "active": store.active})
                continue
            prop = Proposal(t, j.result.policy, j.result.Q)
            prop_version, prop_V = j.version, j.result.V
            log.append({"t": t, "event": "install_result", "job_version": j.version,
                        "active": store.active})
        if holding or store.hold:
            # external hold: no modeled action is chosen; the robot stays put
            # while the worker moves (simulated with Wait dynamics)
            out["hold"][t] = 1
            log.append(audit_record(t, store.active, prop_version, None, None,
                                    None, None, None, "hold"))
            s = env.sample_next(s, wait, rng)
            continue
        v = store.current
        ver = Version(v.activated_at, v.rule, v.mask)
        rc, wc, ld = env.states[s]
        w_hat, wset = perceive(env, rc, wc, noise, rng)
        s_hat = env.index[(rc, w_hat, ld)]
        a, adm, reason = gate(ver, prop, rc, wset, ld, s_hat)
        executed = a
        if a is not None and not env.A0[s, a]:
            executed = wait if (adm is None or wait in adm) else None
        log.append(audit_record(t, store.active, prop_version, sorted(wset), adm,
                                _proposed_action(prop, s_hat, env.A), a, executed,
                                reason))
        if executed is None:
            out["hold"][t] = 1
            s = env.sample_next(s, wait, rng)
            continue
        out["violation"][t] = float(not v.mask[s, executed])
        out["deliveries"][t] = float(executed == place)
        out["repair"][t] = float(reason == "repair")
        out["fast"][t] = float(env.fast_mask[executed])
        out["mismatch"][t] = float(prop_version != store.active)
        s = env.sample_next(s, executed, rng)
    return {"series": out, "audit": log, "activations": activations,
            "discarded": discarded, "states": states, "store": store}


def prop_spec(store, version):
    return store.versions[version].spec
