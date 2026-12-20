"""FrozenLake 8x8 as an ICMDP: a standard tabular benchmark for the second
domain of the evaluation (E11).

The map and dynamics are those of Gymnasium's FrozenLake8x8-v1 with
is_slippery=True: the agent starts in the top-left cell and must reach the
goal G in the bottom-right cell without falling into a hole H. Each move
goes in the intended direction or in one of the two perpendicular
directions, each with probability 1/3; moving into the border leaves the
agent in place. Reaching G earns 1; G and H are absorbing with reward 0
afterwards. Gymnasium ends episodes at G or H, which is the same discounted
problem; it also truncates episodes at 200 steps, which this
infinite-horizon model does not. Gymnasium is not needed: the map is
embedded, and `check_against_gymnasium` compares the transition model with
Gymnasium's when it is installed.

Fields exposed to the intent language: hole_N, hole_E, hole_S, hole_W
(bool), whether the neighbouring cell in that direction is a hole.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .spec import TOP, Atom, Context, Not, And

MAP_8X8 = ("SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
           "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG")
# Gymnasium's action order: LEFT, DOWN, RIGHT, UP
DIRS = {"W": (0, -1), "S": (1, 0), "E": (0, 1), "N": (-1, 0)}
ACTIONS = tuple(f"move_{d}" for d in DIRS)
PERP = {"W": ("N", "S"), "E": ("N", "S"), "N": ("W", "E"), "S": ("W", "E")}


def make_context() -> Context:
    schema = {f"hole_{d}": ("bool",) for d in DIRS}
    alpha = {a: TOP for a in ACTIONS}          # every move is always available
    return Context(ACTIONS, schema, alpha, TOP, {})


def not_surrounded() -> object:
    """Domain invariant that holds on the 8x8 map: no cell has holes on all
    four sides."""
    return Not(And(*[Atom(f"hole_{d}", "==", True) for d in DIRS]))


class FrozenLake:
    def __init__(self, desc=MAP_8X8, gamma=0.99, slippery=True):
        self.desc, self.gamma = tuple(desc), gamma
        self.n = n = len(desc)
        self.cells = [(r, c) for r in range(n) for c in range(n)]
        self.S, self.A = n * n, len(ACTIONS)
        self.ctx = make_context()
        P = [sp.lil_matrix((self.S, self.S)) for _ in ACTIONS]
        R = np.zeros((self.S, self.A))
        for i, (r, c) in enumerate(self.cells):
            for j, a in enumerate(ACTIONS):
                if desc[r][c] in "HG":
                    P[j][i, i] = 1.0
                    continue
                d = a[-1]
                outs = ([(d, 1 / 3), (PERP[d][0], 1 / 3), (PERP[d][1], 1 / 3)]
                        if slippery else [(d, 1.0)])
                for d2, p in outs:
                    k = self.step_cell(r, c, d2)
                    P[j][i, k] += p
                    if desc[k // n][k % n] == "G":
                        R[i, j] += p
        self.P = [m.tocsr() for m in P]
        self.R = R
        self.A0 = np.ones((self.S, self.A), dtype=bool)
        self.rho = np.zeros(self.S)
        self.rho[0] = 1.0
        self.Rmax, self.Rmin = float(R.max()), float(R.min())
        self.F = [self.fields(rc) for rc in self.cells]
        self.terminal = np.array([desc[r][c] in "HG" for r, c in self.cells])
        self.hole = np.array([desc[r][c] == "H" for r, c in self.cells])
        self._succ = {}
        for j in range(self.A):
            M = self.P[j]
            for i in range(self.S):
                lo, hi = M.indptr[i], M.indptr[i + 1]
                self._succ[(i, j)] = (M.indices[lo:hi], np.cumsum(M.data[lo:hi]))

    def step_cell(self, r, c, d) -> int:
        dr, dc = DIRS[d]
        r2, c2 = min(max(r + dr, 0), self.n - 1), min(max(c + dc, 0), self.n - 1)
        return r2 * self.n + c2

    def is_hole(self, r, c) -> bool:
        return 0 <= r < self.n and 0 <= c < self.n and self.desc[r][c] == "H"

    def fields(self, rc) -> dict:
        r, c = rc
        return {f"hole_{d}": self.is_hole(r + dr, c + dc) for d, (dr, dc) in DIRS.items()}

    def mask(self, rule) -> np.ndarray:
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
        return 0


def check_against_gymnasium(env: FrozenLake) -> float:
    """Largest absolute difference between this transition model and
    Gymnasium's FrozenLake8x8-v1 (is_slippery=True), and between expected
    rewards. Requires gymnasium."""
    import gymnasium as gym
    g = gym.make("FrozenLake8x8-v1", is_slippery=True).unwrapped
    err = 0.0
    for i in range(env.S):
        for j in range(env.A):
            row = np.zeros(env.S)
            rew = 0.0
            terminal_now = env.terminal[i]
            for p, k, rwd, _done in g.P[i][j]:
                if terminal_now:
                    break
                row[k] += p
                rew += p * rwd
            if terminal_now:
                row[i] = 1.0
            err = max(err, float(np.max(np.abs(row - env.P[j][i].toarray().ravel()))),
                      abs(rew - env.R[i, j]))
    return err
