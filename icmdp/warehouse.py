"""Warehouse-robot ICMDP used in the paper's evaluation.

A mobile robot shuttles orders from a pick station P to a packing station D.
The direct route is a two-cell-wide shared aisle in which a human worker moves
stochastically; the alternative is a longer perimeter corridor with no
workers. Cells are CELL_M meters; a slow move covers one cell and a fast move
up to `fast_cells` cells.

State: (robot cell, worker cell, load). Fields exposed to the intent language:
    dhum (real, meters), load (bool), zone (enum), free_N/E/S/W (bool).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .spec import TOP, And, Atom, Context


def make_layout(length: int = 15, shelf_rows: int = 4) -> tuple:
    """Two-row shared aisle (P at its west end, D at its east end) between two
    shelving blocks of `shelf_rows` rows, surrounded by a perimeter corridor
    with a fire-exit doorway X on the south side. `length` is the number of
    interior columns."""
    W = length + 2
    wall = "#" * W
    corridor = "#" + "." * length + "#"
    shelf = "#." + "#" * (length - 2) + ".#"
    aisle_a = "#P" + "." * (length - 2) + "D#"
    south = list(corridor)
    south[W // 2] = "X"
    rows = ([wall, corridor] + [shelf] * shelf_rows + [aisle_a, corridor]
            + [shelf] * shelf_rows + ["".join(south), wall])
    return tuple(rows)


LAYOUT = make_layout()
CELL_M = 0.5  # cell edge length (m)
DIRS = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
ACTIONS = tuple([f"slow_{d}" for d in DIRS] + [f"fast_{d}" for d in DIRS]
                + ["Pick", "Place", "Wait"])
FAST = tuple(a for a in ACTIONS if a.startswith("fast_"))
ZONES = ("perimeter", "aisle", "pick", "packing", "doorway")


def make_context(dmax: float = 15.0) -> Context:
    schema = {
        "dhum": ("real", 0.0, dmax),
        "load": ("bool",),
        "zone": ("enum", ZONES),
        **{f"free_{d}": ("bool",) for d in DIRS},
    }
    alpha = {}
    for a in ACTIONS:
        if a.startswith(("slow_", "fast_")):
            alpha[a] = Atom(f"free_{a[-1]}", "==", True)
        elif a == "Pick":
            alpha[a] = And(Atom("load", "==", False), Atom("zone", "==", "pick"))
        elif a == "Place":
            alpha[a] = And(Atom("load", "==", True), Atom("zone", "==", "packing"))
        else:
            alpha[a] = TOP
    iota = And(Atom("dhum", ">=", 0.0), Atom("dhum", "<=", dmax))
    units = {("dhum", "m"): 1.0, ("dhum", "ft"): 0.3048, ("dhum", "cm"): 0.01}
    return Context(ACTIONS, schema, alpha, iota, units)


@dataclass
class Warehouse:
    cell_m: float = CELL_M     # cell edge length in meters
    p_stay: float = 0.5        # worker stays put with this probability
    p_slip: float = 0.1        # fast move falls one cell short
    fast_cells: int = 3        # cells covered by an unobstructed fast move
    gamma: float = 0.95
    r_place: float = 10.0
    c_time: float = 0.1
    c_fast: float = 0.1
    layout: tuple = LAYOUT
    worker_cols: tuple = (4, 12)   # worker region: aisle rows, these columns
    ctx: Context = field(default_factory=make_context)

    def __post_init__(self):
        g = self.layout
        self.H, self.W = len(g), len(g[0])
        prow = next(r for r, row in enumerate(g) if "P" in row)
        self.aisle_rows = (prow, prow + 1)
        self.free = {(r, c) for r in range(self.H) for c in range(self.W) if g[r][c] != "#"}
        self.cells = sorted(self.free)
        self.pick = next((r, c) for r, c in self.cells if g[r][c] == "P")
        self.pack = next((r, c) for r, c in self.cells if g[r][c] == "D")
        lo, hi = self.worker_cols
        self.wcells = [(r, c) for r in self.aisle_rows for c in range(lo, hi + 1)]
        self.states = [(rc, wc, ld) for rc in self.cells for wc in self.wcells
                       for ld in (False, True) if rc != wc]
        self.index = {s: i for i, s in enumerate(self.states)}
        self.S, self.A = len(self.states), len(ACTIONS)
        self.aidx = {a: i for i, a in enumerate(ACTIONS)}
        self.fast_mask = np.array([a in FAST for a in ACTIONS])
        self._build()

    # ------------------------------------------------------------------ fields
    def zone(self, rc):
        ch = self.layout[rc[0]][rc[1]]
        if ch == "P":
            return "pick"
        if ch == "D":
            return "packing"
        if ch == "X":
            return "doorway"
        if rc[0] in self.aisle_rows and 1 < rc[1] < self.W - 2:
            return "aisle"
        return "perimeter"

    def dist(self, rc, wc) -> float:
        return self.cell_m * float(np.hypot(rc[0] - wc[0], rc[1] - wc[1]))

    def cell_free(self, cell, wc) -> bool:
        return cell in self.free and cell != wc

    def fields(self, s) -> dict:
        rc, wc, ld = s
        f = {"dhum": self.dist(rc, wc), "load": ld, "zone": self.zone(rc)}
        for d, (dr, dc) in DIRS.items():
            f[f"free_{d}"] = self.cell_free((rc[0] + dr, rc[1] + dc), wc)
        return f

    def valsets(self, rc, wset, ld) -> dict:
        """Per-field value sets for robot cell rc, load ld, and a set wset of
        possible worker cells (set-valued estimate, Assumption A1')."""
        v = {"dhum": {self.dist(rc, w) for w in wset}, "load": {ld},
             "zone": {self.zone(rc)}}
        for d, (dr, dc) in DIRS.items():
            nxt = (rc[0] + dr, rc[1] + dc)
            v[f"free_{d}"] = {self.cell_free(nxt, w) for w in wset}
        return v

    # ------------------------------------------------------------- dynamics
    def robot_outcomes(self, rc, wc, a):
        """List of (prob, new robot cell). Assumes a is available."""
        if a.startswith(("slow_", "fast_")):
            dr, dc = DIRS[a[-1]]
            one = (rc[0] + dr, rc[1] + dc)
            if a.startswith("slow_"):
                return [(1.0, one)]
            reach = 1
            while reach < self.fast_cells and self.cell_free(
                    (rc[0] + (reach + 1) * dr, rc[1] + (reach + 1) * dc), wc):
                reach += 1
            if reach > 1:
                full = (rc[0] + reach * dr, rc[1] + reach * dc)
                short = (rc[0] + (reach - 1) * dr, rc[1] + (reach - 1) * dc)
                return [(1 - self.p_slip, full), (self.p_slip, short)]
            return [(1.0, one)]
        return [(1.0, rc)]

    def worker_outcomes(self, wc, rc_new):
        nbrs = [(wc[0] + dr, wc[1] + dc) for dr, dc in DIRS.values()]
        nbrs = [n for n in nbrs if n in self.wset_lookup and n != rc_new]
        if not nbrs:
            return [(1.0, wc)]
        out = [(self.p_stay, wc)]
        out += [((1 - self.p_stay) / len(nbrs), n) for n in nbrs]
        return out

    def _build(self):
        self.wset_lookup = set(self.wcells)
        S, A = self.S, self.A
        self.F = [self.fields(s) for s in self.states]
        self.A0 = np.zeros((S, A), dtype=bool)
        self.R = np.zeros((S, A))
        rows = [[] for _ in range(A)]
        cols = [[] for _ in range(A)]
        vals = [[] for _ in range(A)]
        from .spec import evaluate
        for i, s in enumerate(self.states):
            rc, wc, ld = s
            for j, a in enumerate(ACTIONS):
                avail = evaluate(self.ctx.alpha[a], self.F[i])
                self.A0[i, j] = avail
                r = -self.c_time - (self.c_fast if a in FAST else 0.0)
                if a == "Place" and avail:
                    r += self.r_place
                self.R[i, j] = r
                if not avail:          # self-loop placeholder, never used
                    rows[j].append(i); cols[j].append(i); vals[j].append(1.0)
                    continue
                ld2 = True if a == "Pick" else (False if a == "Place" else ld)
                for p1, rc2 in self.robot_outcomes(rc, wc, a):
                    for p2, wc2 in self.worker_outcomes(wc, rc2):
                        rows[j].append(i)
                        cols[j].append(self.index[(rc2, wc2, ld2)])
                        vals[j].append(p1 * p2)
        self.P = [sp.csr_matrix((vals[j], (rows[j], cols[j])), shape=(S, S))
                  for j in range(A)]
        # sampling tables for fast rollouts
        self._succ = {}
        for j in range(A):
            M = self.P[j]
            for i in range(S):
                lo, hi = M.indptr[i], M.indptr[i + 1]
                self._succ[(i, j)] = (M.indices[lo:hi], np.cumsum(M.data[lo:hi]))
        # start distribution: robot at P, empty, worker anywhere
        self.rho = np.zeros(S)
        for wc in self.wcells:
            self.rho[self.index[(self.pick, wc, False)]] = 1.0
        self.rho /= self.rho.sum()
        avail_r = self.R[self.A0]
        self.Rmax, self.Rmin = float(avail_r.max()), float(avail_r.min())

    # ------------------------------------------------------------ utilities
    def mask(self, rule) -> np.ndarray:
        """Effective admissible sets A_I(s) as an S x A boolean array, obtained
        by evaluating the compiled rule on every state's fields."""
        M = np.zeros((self.S, self.A), dtype=bool)
        for i, f in enumerate(self.F):
            perm = rule.permitted(f)
            for j, a in enumerate(ACTIONS):
                M[i, j] = self.A0[i, j] and a in perm
        return M

    def sample_next(self, i, j, rng) -> int:
        idx, cdf = self._succ[(i, j)]
        return int(idx[np.searchsorted(cdf, rng.random() * cdf[-1])])

    def sample_start(self, rng) -> int:
        return int(rng.choice(self.S, p=self.rho))

    def render(self, s) -> str:
        rc, wc, ld = s
        rows = [list(r) for r in self.layout]
        rows[wc[0]][wc[1]] = "h"
        rows[rc[0]][rc[1]] = "R" if ld else "r"
        return "\n".join("".join(r) for r in rows)
