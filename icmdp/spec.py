"""Typed intent language, validator, compiler, three-valued evaluation, and
static checks (paper Sections IV-B to IV-E).

Grammar:
    g   ::= { prohibit(a, phi) }
    phi ::= TOP | q | NOT phi | phi AND phi | phi OR phi
    q   ::= h op u        (a field h compared with a constant u)

A *schema* (part of the grounding context x) gives each field a domain:
    ("real", lo, hi) | ("enum", (v1, v2, ...)) | ("bool",)
"""
from __future__ import annotations

import itertools
import operator
from dataclasses import dataclass
from typing import Iterable, Mapping

# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------
OPS = {
    "<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt,
    "==": operator.eq, "!=": operator.ne,
}


class Formula:
    def __and__(self, other): return And(self, other)
    def __or__(self, other): return Or(self, other)
    def __invert__(self): return Not(self)


@dataclass(frozen=True)
class Top(Formula):
    def __repr__(self): return "TOP"


TOP = Top()
BOTTOM = None  # placeholder, defined below once Not exists


@dataclass(frozen=True)
class Atom(Formula):
    field: str
    op: str
    const: object

    def __repr__(self): return f"({self.field} {self.op} {self.const!r})"


@dataclass(frozen=True)
class Not(Formula):
    arg: Formula

    def __repr__(self): return f"NOT {self.arg!r}"


@dataclass(frozen=True)
class And(Formula):
    args: tuple

    def __init__(self, *args):
        object.__setattr__(self, "args", tuple(args))

    def __repr__(self): return "(" + " AND ".join(map(repr, self.args)) + ")"


@dataclass(frozen=True)
class Or(Formula):
    args: tuple

    def __init__(self, *args):
        object.__setattr__(self, "args", tuple(args))

    def __repr__(self): return "(" + " OR ".join(map(repr, self.args)) + ")"


BOTTOM = Not(TOP)


def fields_of(phi: Formula) -> set:
    if isinstance(phi, Atom):
        return {phi.field}
    if isinstance(phi, Not):
        return fields_of(phi.arg)
    if isinstance(phi, (And, Or)):
        return set().union(*(fields_of(a) for a in phi.args)) if phi.args else set()
    return set()


def size(phi: Formula) -> int:
    if isinstance(phi, Not):
        return 1 + size(phi.arg)
    if isinstance(phi, (And, Or)):
        return 1 + sum(size(a) for a in phi.args)
    return 1


# ---------------------------------------------------------------------------
# Two-valued and three-valued (Kleene) evaluation
# ---------------------------------------------------------------------------
def evaluate(phi: Formula, sigma: Mapping) -> bool:
    """eval_x(phi, s) on a field assignment sigma."""
    if isinstance(phi, Top):
        return True
    if isinstance(phi, Atom):
        return OPS[phi.op](sigma[phi.field], phi.const)
    if isinstance(phi, Not):
        return not evaluate(phi.arg, sigma)
    if isinstance(phi, And):
        return all(evaluate(a, sigma) for a in phi.args)
    if isinstance(phi, Or):
        return any(evaluate(a, sigma) for a in phi.args)
    raise TypeError(phi)


UNKNOWN = None  # Kleene third value; True / False are the other two


def kleene(phi: Formula, valsets: Mapping) -> bool | None:
    """Three-valued evaluation of phi on a set-valued estimate (Prop. IV.6(c)).

    valsets maps each field to the finite set of values it may take.
    Returns True if phi holds for every value of each field, False if it holds
    for none, None (unknown) otherwise. Each atom and connective is visited once.
    """
    if isinstance(phi, Top):
        return True
    if isinstance(phi, Atom):
        f = OPS[phi.op]
        vals = [f(v, phi.const) for v in valsets[phi.field]]
        if all(vals):
            return True
        if not any(vals):
            return False
        return UNKNOWN
    if isinstance(phi, Not):
        v = kleene(phi.arg, valsets)
        return None if v is None else (not v)
    if isinstance(phi, And):
        out = True
        for a in phi.args:
            v = kleene(a, valsets)
            if v is False:
                return False
            if v is None:
                out = None
        return out
    if isinstance(phi, Or):
        out = False
        for a in phi.args:
            v = kleene(a, valsets)
            if v is True:
                return True
            if v is None:
                out = None
        return out
    raise TypeError(phi)


# ---------------------------------------------------------------------------
# Specifications, validation (v_x), and compilation (c)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Prohibit:
    action: str
    cond: Formula


Spec = tuple  # tuple[Prohibit, ...]


class ValidationError(ValueError):
    pass


@dataclass
class Context:
    """Grounding context x: action vocabulary, field schema, declared
    availability conditions alpha_a, and domain invariant iota_x."""
    actions: tuple
    schema: dict
    alpha: dict
    iota: Formula = TOP
    units: dict = None  # optional unit conversions for real fields

    def __post_init__(self):
        self.units = self.units or {}


def _parse_formula(obj, ctx: Context) -> Formula:
    """Validate a raw JSON-like formula against the schema."""
    if obj is True or obj == "TOP":
        return TOP
    if not isinstance(obj, dict) or len(obj) != 1:
        raise ValidationError(f"malformed formula: {obj!r}")
    (tag, body), = obj.items()
    if tag == "not":
        return Not(_parse_formula(body, ctx))
    if tag in ("and", "or"):
        if not isinstance(body, list) or not body:
            raise ValidationError(f"{tag} needs a non-empty list")
        parts = [_parse_formula(b, ctx) for b in body]
        return And(*parts) if tag == "and" else Or(*parts)
    if tag == "atom":
        try:
            field, op, const = body["field"], body["op"], body["value"]
        except (KeyError, TypeError):
            raise ValidationError(f"malformed atom: {body!r}")
        if field not in ctx.schema:
            raise ValidationError(f"unknown field {field!r}")
        if op not in OPS:
            raise ValidationError(f"unknown operator {op!r}")
        dom = ctx.schema[field]
        if dom[0] == "real":
            if isinstance(const, bool) or not isinstance(const, (int, float)):
                raise ValidationError(f"{field} needs a number, got {const!r}")
            unit = body.get("unit")
            if unit is not None:
                conv = ctx.units.get((field, unit))
                if conv is None:
                    raise ValidationError(f"unit {unit!r} not grounded for {field}")
                const = float(const) * conv
            if not dom[1] <= const <= dom[2]:
                raise ValidationError(f"{field} constant {const} out of domain")
        elif dom[0] == "enum":
            if const not in dom[1]:
                raise ValidationError(f"{const!r} not in domain of {field}")
            if op not in ("==", "!="):
                raise ValidationError(f"order comparison on enum field {field}")
        elif dom[0] == "bool":
            if not isinstance(const, bool) or op not in ("==", "!="):
                raise ValidationError(f"bad boolean atom on {field}")
        return Atom(field, op, const)
    raise ValidationError(f"unknown connective {tag!r}")


def validate(raw: list, ctx: Context) -> Spec:
    """Deterministic validator v_x: raw parser output -> validated spec, or
    raises ValidationError (the paper's bottom).
    Contract: every prohibition must state its condition explicitly; an
    omitted "when" is a missing required value, not an unconditional rule
    (that must be written "TOP"). An empty list is not a specification
    either: the parser found nothing to enforce, which calls for
    clarification rather than activating an empty rule."""
    try:
        return _validate(raw, ctx)
    except ValidationError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        # any other malformed input is rejected, never passed on
        raise ValidationError(f"malformed specification: {e}") from e


def _validate(raw, ctx: Context) -> Spec:
    if not isinstance(raw, list):
        raise ValidationError("specification must be a list of prohibitions")
    if not raw:
        raise ValidationError("empty specification")
    out = []
    for item in raw:
        if not isinstance(item, dict) or item.get("type") != "prohibit":
            raise ValidationError(f"only prohibitions are supported: {item!r}")
        acts = item.get("actions")
        if isinstance(acts, str):
            acts = [acts]
        if not acts:
            raise ValidationError("prohibition without actions")
        if "when" not in item:
            raise ValidationError("prohibition without a condition (use TOP "
                                  "for an unconditional rule)")
        cond = _parse_formula(item["when"], ctx)
        for a in acts:
            if a not in ctx.actions:
                raise ValidationError(f"unknown action {a!r}")
            out.append(Prohibit(a, cond))
    return tuple(out)


def prohibition_condition(spec: Spec, a: str) -> Formula:
    """phi_a^g: disjunction of the conditions of prohibitions on a."""
    conds = [p.cond for p in spec if p.action == a]
    if not conds:
        return BOTTOM
    return conds[0] if len(conds) == 1 else Or(*conds)


@dataclass
class CompiledRule:
    """c(g): a reusable predicate evaluable on any field assignment."""
    spec: Spec
    ctx: Context
    version: int = 0

    def __post_init__(self):
        self.phi = {a: prohibition_condition(self.spec, a) for a in self.ctx.actions}

    def permitted(self, sigma) -> set:
        """I(s) for an exact assignment."""
        return {a for a in self.ctx.actions if not evaluate(self.phi[a], sigma)}

    def admissible(self, sigma) -> set:
        """A_I(s) = A_0(s) intersect I(s)."""
        return {a for a in self.ctx.actions
                if evaluate(self.ctx.alpha[a], sigma) and not evaluate(self.phi[a], sigma)}

    def robust_admissible(self, valsets) -> set:
        """Kleene under-approximation of A_I^rob (Prop. IV.6(c))."""
        return {a for a in self.ctx.actions
                if kleene(self.ctx.alpha[a], valsets) is True
                and kleene(self.phi[a], valsets) is False}


def compile_spec(spec: Spec, ctx: Context, version: int = 0) -> CompiledRule:
    return CompiledRule(spec, ctx, version)


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------
def _constants(phi: Formula, acc: dict):
    if isinstance(phi, Atom):
        acc.setdefault(phi.field, set()).add(phi.const)
    elif isinstance(phi, Not):
        _constants(phi.arg, acc)
    elif isinstance(phi, (And, Or)):
        for a in phi.args:
            _constants(a, acc)


def representatives(phi: Formula, schema: dict) -> dict:
    """Per-field representative values: every atom over a field is constant
    on the classes cut out by the constants, which keeps the search finite."""
    consts: dict = {}
    _constants(phi, consts)
    reps = {}
    for f in fields_of(phi):
        dom = schema[f]
        if dom[0] == "bool":
            reps[f] = [False, True]
        elif dom[0] == "enum":
            reps[f] = list(dom[1])
        else:
            lo, hi = dom[1], dom[2]
            cs = sorted(c for c in consts.get(f, ()) if lo <= c <= hi)
            pts = {lo, hi, *cs}
            grid = sorted({lo, *cs, hi})
            pts.update((x + y) / 2 for x, y in zip(grid, grid[1:]))
            reps[f] = sorted(pts)
    return reps


def find_model(phi: Formula, schema: dict):
    """Return a satisfying field assignment of phi, or None if unsatisfiable.

    Exhaustive search over representatives: exponential in the number of
    fields in the worst case (the problem is NP-complete), polynomial for a
    fixed number of fields."""
    reps = representatives(phi, schema)
    names = sorted(reps)
    for combo in itertools.product(*(reps[n] for n in names)):
        sigma = dict(zip(names, combo))
        if evaluate(phi, sigma):
            return sigma
    return None


def infeasibility_formula(spec: Spec, ctx: Context) -> Formula:
    """Phi^g_empty = iota AND AND_a (NOT alpha_a OR phi_a^g)."""
    return And(ctx.iota, *(Or(Not(ctx.alpha[a]), prohibition_condition(spec, a))
                           for a in ctx.actions))


def check_feasible(spec: Spec, ctx: Context):
    """Returns (feasible, witness). witness is an assignment with an empty
    admissible set when infeasible."""
    w = find_model(infeasibility_formula(spec, ctx), ctx.schema)
    return w is None, w


def vacuous(spec: Spec, ctx: Context, j: int) -> bool:
    p = spec[j]
    return find_model(And(ctx.iota, ctx.alpha[p.action], p.cond), ctx.schema) is None


def redundant(spec: Spec, ctx: Context, j: int) -> bool:
    p = spec[j]
    others = [q.cond for k, q in enumerate(spec) if k != j and q.action == p.action]
    rest = Or(*others) if others else BOTTOM
    return find_model(And(ctx.iota, ctx.alpha[p.action], p.cond, Not(rest)),
                      ctx.schema) is None


def at_least_as_restrictive(g_new: Spec, g_old: Spec, ctx: Context) -> bool:
    """g_new <= g_old: g_new is at least as restrictive as g_old."""
    for a in ctx.actions:
        phi = And(ctx.iota, ctx.alpha[a], prohibition_condition(g_old, a),
                  Not(prohibition_condition(g_new, a)))
        if find_model(phi, ctx.schema) is not None:
            return False
    return True


def static_report(spec: Spec, ctx: Context) -> dict:
    feasible, witness = check_feasible(spec, ctx)
    return {
        "feasible": feasible,
        "witness": witness,
        "vacuous": [j for j in range(len(spec)) if vacuous(spec, ctx, j)],
        "redundant": [j for j in range(len(spec)) if redundant(spec, ctx, j)],
    }


def actions_matching(ctx: Context, pred) -> list:
    return [a for a in ctx.actions if pred(a)]


__all__ = [n for n in dir() if not n.startswith("_")]
