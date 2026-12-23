"""Solution methods: value iteration restricted to the admissible sets,
exact policy evaluation, the zero-budget CMDP linear program, and masked
or penalized tabular Q-learning."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linprog

NEG = -np.inf

# Ties. Actions whose value is within TIE_TOL of the best admissible value
# count as tied, and the lowest action index among them is chosen. Exact ties
# occur in the models (e.g. 48 warehouse states for the runtime-only gate), so
# without a tolerance the choice would depend on rounding in the values and
# differ between solvers that agree to 1e-12.
TIE_TOL = 1e-9


def tie_sets(Q, mask, tol=TIE_TOL):
    """S x A boolean array: the admissible actions within tol of the best
    admissible value in each state."""
    Qm = np.where(mask, Q, NEG)
    best = Qm.max(axis=1, keepdims=True)
    return mask & (Qm >= best - tol)


def greedy(Q, mask, tol=TIE_TOL):
    """Best admissible action per state; ties go to the lowest index."""
    return tie_sets(Q, mask, tol).argmax(axis=1)


def backup(env, V, R=None):
    """Q(s,a) = R(s,a) + gamma * sum_s' P(s'|s,a) V(s') for all pairs."""
    R = env.R if R is None else R
    PV = np.column_stack([P @ V for P in env.P])
    return R + env.gamma * PV


@dataclass
class VIResult:
    """V: values over the admissible sets. Q: Bellman scores
    R(s,a) + gamma P_a V(s) on every baseline-available pair, including
    pairs the rule excludes (the paper's Q_I^*), so a later rule that admits
    them can still repair with them; unavailable pairs are -inf. policy:
    greedy action over the admissible sets."""
    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray
    iters: int
    seconds: float
    trace: list | None = None


def value_iteration(env, mask, V0=None, eps=1e-6, R=None, max_iter=100_000,
                    record=False) -> VIResult:
    """Value iteration over the admissible sets. mask is the S x A admissible-set
    array and V0 the warm start. Stops when ||V_k - V_{k-1}|| <= eps (1-gamma) / (2 gamma)."""
    if not mask.any(axis=1).all():
        raise ValueError("empty admissible set: Assumption A4 fails")
    g = env.gamma
    V = np.zeros(env.S) if V0 is None else V0.astype(float).copy()
    thresh = eps * (1 - g) / (2 * g)
    trace = [V.copy()] if record else None
    t0 = time.perf_counter()
    for k in range(1, max_iter + 1):
        Q = backup(env, V, R)
        Q[~mask] = NEG
        Vn = Q.max(axis=1)
        diff = np.max(np.abs(Vn - V))
        V = Vn
        if record:
            trace.append(V.copy())
        if diff <= thresh:
            break
    secs = time.perf_counter() - t0
    Q = backup(env, V, R)
    Q[~env.A0] = NEG
    policy = greedy(Q, mask)
    return VIResult(V, Q, policy, k, secs, trace)


def solve_exact(env, mask, R=None):
    """Optimal value to near machine precision (used as ground truth)."""
    return value_iteration(env, mask, eps=1e-11, R=R)


def one_hot(env, det_policy) -> np.ndarray:
    pi = np.zeros((env.S, env.A))
    pi[np.arange(env.S), det_policy] = 1.0
    return pi


def evaluate(env, pi, r=None):
    """Exact discounted value of a stationary policy pi (S x A probabilities)
    for per-pair signal r (default: env.R)."""
    r = env.R if r is None else r
    P_pi = sp.csr_matrix((env.S, env.S))
    for j, P in enumerate(env.P):
        w = pi[:, j]
        if np.any(w):
            P_pi = P_pi + sp.diags(w) @ P
    r_pi = (pi * np.where(pi > 0, r, 0.0)).sum(axis=1)
    A = sp.identity(env.S, format="csc") - env.gamma * P_pi.tocsc()
    return spla.spsolve(A, r_pi)


def gate_policy(Q_proposal, mask):
    """Runtime-only gate: best admissible action by the proposal's action
    values, ties to the lowest index (TIE_TOL)."""
    return greedy(Q_proposal, mask)


def gate_tie_range(env, Q_proposal, mask):
    """Value of the runtime-only gate under the best and under the worst
    choice among tied actions, as two value vectors, and the number of states
    with a tie. Choosing among the tied actions is itself an MDP restricted
    to the tie sets, so both extremes are exact optima (the worst one under
    reward -R)."""
    T = tie_sets(Q_proposal, mask)
    best = solve_exact(env, T).V
    worst = -solve_exact(env, T, R=-env.R).V
    return best, worst, int((T.sum(axis=1) > 1).sum())


def cmdp_lp(env, cost, budget=0.0, avail=None):
    """Occupancy-measure LP for the CMDP max R.x s.t. flow constraints and
    cost.x <= budget, over baseline-available pairs. Returns (policy, value
    at rho, seconds)."""
    avail = env.A0 if avail is None else avail
    si, ai = np.nonzero(avail)
    n = len(si)
    g = env.gamma
    # flow: sum_a x(s',a) - g sum_{s,a} P(s'|s,a) x(s,a) = rho(s')
    E = sp.csr_matrix((np.ones(n), (si, np.arange(n))), shape=(env.S, n))
    r_, c_, v_ = [], [], []
    for k in range(env.A):
        sel = np.nonzero(ai == k)[0]
        if len(sel):
            sub = env.P[k][si[sel]].tocoo()          # |sel| x S
            r_.append(sub.col); c_.append(sel[sub.row]); v_.append(sub.data)
    PT = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))),
                       shape=(env.S, n))
    A_eq = (E - g * PT).tocsc()
    c_obj = -env.R[si, ai]
    A_ub = sp.csr_matrix(cost[si, ai].reshape(1, -1))
    t0 = time.perf_counter()
    res = linprog(c_obj, A_ub=A_ub, b_ub=[budget], A_eq=A_eq, b_eq=env.rho,
                  bounds=(0, None), method="highs")
    secs = time.perf_counter() - t0
    if res.status != 0:
        return None, None, secs, res.message
    x = np.zeros((env.S, env.A))
    x[si, ai] = res.x
    occ = x.sum(axis=1, keepdims=True)
    pi = np.where(occ > 1e-12, x / np.maximum(occ, 1e-300), 0.0)
    # unvisited states: any baseline-available action (irrelevant from rho)
    unvisited = occ[:, 0] <= 1e-12
    first = avail.argmax(axis=1)
    pi[unvisited] = 0.0
    pi[np.nonzero(unvisited)[0], first[unvisited]] = 1.0
    return pi, -res.fun, secs, res.message


def q_learning(env, mask, steps, rng, *, R=None, alpha=0.1, eps=0.1,
               horizon=200, cost=None, eval_every=None, eval_fn=None, q0=0.0,
               exploring_starts=False):
    """Tabular epsilon-greedy Q-learning restricted to `mask` (masked Q-learning
    when mask = A_I; plain or penalized Q-learning when mask = A_0).
    Returns Q, cumulative executed-violation counts (w.r.t. `cost`), and
    optional evaluation checkpoints."""
    R = env.R if R is None else R
    g = env.gamma
    Q = np.full((env.S, env.A), float(q0))   # q0 > 0: optimistic exploration
    Q[~mask] = NEG
    adm = [np.nonzero(mask[i])[0] for i in range(env.S)]
    viol = np.zeros(steps, dtype=np.int64)
    checkpoints = []
    def start():
        # exploring starts: episodes begin in a uniformly random state
        return int(rng.integers(env.S)) if exploring_starts else env.sample_start(rng)

    s = start()
    t_ep = 0
    total = 0
    for t in range(steps):
        acts = adm[s]
        if rng.random() < eps:
            a = int(acts[rng.integers(len(acts))])
        else:
            q = Q[s, acts]
            a = int(acts[rng.choice(np.flatnonzero(q == q.max()))])
        s2 = env.sample_next(s, a, rng)
        if cost is not None and cost[s, a] > 0:
            total += 1
        viol[t] = total
        y = R[s, a] + g * Q[s2, adm[s2]].max()
        Q[s, a] += alpha * (y - Q[s, a])
        s = s2
        t_ep += 1
        if t_ep >= horizon:
            s, t_ep = start(), 0
        if eval_every and (t + 1) % eval_every == 0:
            checkpoints.append((t + 1, eval_fn(Q)))
    return Q, viol, checkpoints


def lagrangian_q_learning(env, steps, rng, cost, *, budget=0.0, lr_dual=0.05,
                          alpha=0.1, eps=0.1, horizon=200, eval_every=None,
                          eval_fn=None, exploring_starts=False):
    """Tabular primal-dual (Lagrangian) Q-learning for the CMDP with discounted
    cost `cost` and budget `budget`, over the baseline actions A_0.

    Two tables are learned off-policy, Q_R for the reward and Q_C for the
    cost; the behaviour is epsilon-greedy on Q_R - lam * Q_C, and both tables
    bootstrap on the action that maximizes Q_R - lam * Q_C at the next state.
    After each episode the multiplier takes a projected dual-ascent step,
        lam <- max(0, lam + lr_dual * (episode discounted cost - budget)).
    Returns the combined table Q_R - lam * Q_C, cumulative violation counts,
    checkpoints, and the multiplier trajectory (one value per checkpoint)."""
    g = env.gamma
    mask = env.A0
    QR = np.zeros((env.S, env.A)); QC = np.zeros((env.S, env.A))
    QR[~mask] = NEG
    adm = [np.nonzero(mask[i])[0] for i in range(env.S)]
    lam = 0.0
    viol = np.zeros(steps, dtype=np.int64)
    checkpoints, lams = [], []

    def start():
        return int(rng.integers(env.S)) if exploring_starts else env.sample_start(rng)

    def combined(s):
        acts = adm[s]
        return acts, QR[s, acts] - lam * QC[s, acts]

    s, t_ep, total, ep_cost = start(), 0, 0, 0.0
    for t in range(steps):
        acts, q = combined(s)
        if rng.random() < eps:
            a = int(acts[rng.integers(len(acts))])
        else:
            a = int(acts[rng.choice(np.flatnonzero(q == q.max()))])
        s2 = env.sample_next(s, a, rng)
        c = float(cost[s, a])
        if c > 0:
            total += 1
        viol[t] = total
        ep_cost += (g ** t_ep) * c
        acts2, q2 = combined(s2)
        b = int(acts2[int(np.argmax(q2))])
        QR[s, a] += alpha * (env.R[s, a] + g * QR[s2, b] - QR[s, a])
        QC[s, a] += alpha * (c + g * QC[s2, b] - QC[s, a])
        s = s2
        t_ep += 1
        if t_ep >= horizon:
            lam = max(0.0, lam + lr_dual * (ep_cost - budget))
            s, t_ep, ep_cost = start(), 0, 0.0
        if eval_every and (t + 1) % eval_every == 0:
            checkpoints.append((t + 1, eval_fn(np.where(mask, QR - lam * QC, NEG))))
            lams.append(lam)
    return QR - lam * QC, viol, checkpoints, lams
