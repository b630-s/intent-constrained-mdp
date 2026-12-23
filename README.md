# Intent-Constrained MDPs: code and experiments

Reference implementation and experiments for the paper *Intent-Constrained
MDPs: Planning-Aware Enforcement of Evolving User Restrictions*
(P. Kulkarni, B. Saini, S. Das).

An operator's instruction, such as "do not move fast when a person is within
2 m", is parsed into a typed specification, validated, and compiled into a
rule that removes actions as a function of state. The same compiled rule is
used by the planner, by a runtime gate on every executed action, by static
checks before the rule is activated, and by a versioned protocol when the
rule changes. This repository contains:

- the intent language, validator, compiler, three-valued evaluation, and
  static checks (`icmdp/spec.py`);
- the runtime gate (Algorithm 2 of the paper) with its audit trace: it
  invokes the fallback, instead of guessing, when the admissible set is
  empty, a condition refers to a field the state estimate lacks, or the
  planner's proposal or action values are missing or invalid; and
  closed-loop rollouts with perception noise (`icmdp/runtime.py`);
- a reference simulation of versioned activation from complete
  specifications, with an atomic rule store, a hold state, and
  version-tagged replanning (`icmdp/activation.py`); edit resolution and
  concurrent dispatch are not simulated;
- value iteration over admissible sets, exact policy evaluation, the
  zero-budget CMDP linear program, and masked, penalized, or Lagrangian
  (primal-dual) Q-learning (`icmdp/solvers.py`);
- a warehouse-robot model (`icmdp/warehouse.py`) and the instruction sets
  used in the experiments (`icmdp/rules.py`, `icmdp/parser_set.py`);
- FrozenLake 8x8 as a second, standard domain (`icmdp/frozenlake.py`; the
  map and slippery dynamics of Gymnasium's FrozenLake8x8-v1, embedded, so
  Gymnasium is not required);
- an LLM parser front end (`icmdp/parser.py`);
- the experiments, figures, and a numerical check of the paper's formal
  statements and of the gate's contract (`check_theory.py`).

## Setup

Python 3.10 to 3.13 (the supplied results used 3.12). Install the pinned
versions in a fresh virtual environment:

    python -m venv .venv
    .venv\Scripts\activate          # Windows; Linux or macOS: source .venv/bin/activate
    pip install -r requirements.txt

`requirements.txt` pins the versions that produced the results. On every
push, GitHub Actions installs them in a fresh environment on Linux and
Windows and runs `check_theory.py` and `crosscheck.py`
(`.github/workflows/checks.yml`).

## Reproducing the results

    python run_all.py            # all experiments, then the figures
    python run_all.py e2 e9      # selected experiments, then the figures
    python run_all.py --plots    # figures only, from results/*.json
    python check_theory.py       # checks the formal statements and the gate, about 1 minute
    python crosscheck.py         # recomputes the exact values with pymdptoolbox, about 2 minutes

`run_all.py` writes `results/*.json` and `figures/*.pdf`, overwriting the
versions in the repository; to compare, run it in a fresh clone and diff.
A full run takes 20 to 30 minutes on a laptop CPU, most of it in E7. Every
reported number is either exact (a finite model solved to machine
precision) or a Monte Carlo average with a fixed seed, so reruns reproduce
the numbers exactly; only timings depend on the machine.
`results/environment.json` records the Python and package versions, the
machine, and the git revision of the source that produced the results.
The supplied results were produced with Python 3.12.3, NumPy 2.2.6,
SciPy 1.14.1 (HiGHS), and Matplotlib 3.9.1 on an AMD Ryzen 7 7840HS under
Windows 11.

## Experiments

| Id | What it measures | Output |
|---|---|---|
| E1 | Unconstrained, penalized, zero-budget CMDP, runtime-only gate, and ICMDP policies on the warehouse task | `e1_baselines.json` |
| E2 | Penalty sweep and the exact critical penalty | `e2_penalty.json`, `fig_penalty.pdf` |
| E3 | Loss of the runtime-only gate as the worker becomes more stationary, with its value under the best and the worst choice among tied actions | `e3_gap.json`, `fig_gap.pdf` |
| E4 | Warm-started versus cold replanning after a large and a small tightening and a loosening | `e4_updates.json` |
| E5 | Perception noise: point-estimate gate, robust gate, robust planning | `e5_noise.json`, `fig_noise.pdf` |
| E6 | Validation and static checks on single instructions and combinations | `e6_static.json` |
| E7 | Masked, penalized (three penalties), Lagrangian, and unconstrained tabular Q-learning (five seeds) | `e7_qlearning.json`, `fig_qlearning.pdf` |
| E8 | The main effects on six sensitivity variants of the instance | `e8_sensitivity.json` |
| E9 | Versioned activation from complete specifications: a tightening while replanning is pending, rejected instructions, out-of-order planner results; per-rollout outcomes and paired confidence intervals | `e9_lifecycle.json`, `fig_updates.pdf` |
| E10 | LLM parser accuracy behind the validator and static checks | `e10_parser.json` |
| E11 | FrozenLake 8x8: static checks, critical penalty, zero-budget CMDP, runtime-only loss, and silent relaxation of an infeasible rule | `e11_frozenlake.json` |
| E12 | Independent check: the exact values of E1-E3 and E11 recomputed with pymdptoolbox instead of our solvers (`python crosscheck.py`) | `e12_crosscheck.json` |

## Checks

    python check_theory.py       # exit code = number of failed checks

`check_theory.py` runs 37 checks on the warehouse instance, state by state
rather than only from the start distribution, and prints one OK or FAIL
line per check. It covers the formal statements (the critical penalty and
its worst case, the zero-budget CMDP and full-support policies, the
runtime-only gate's bound, also for the worst choice among tied actions,
the static order and monotonicity, warm-started
value iteration with the one-sided bound, stale repair, soundness of the
static checks) and the gate's contract: repair of an excluded proposal, by
the same tie rule as the runtime-only gate and unaffected by rounding; the
fallback for a missing proposal, an out-of-range action, missing or
non-finite action values, and a condition over a missing field, also when
the admissible set for that state is already cached; and correct robust
gating across a rule replacement with short-lived version objects.

`python crosscheck.py` (E12) recomputes the exact optima, critical penalties,
and gate values of both domains with pymdptoolbox, independently of
`icmdp/solvers.py`, and exits with code 1 if any value differs by more than
1e-9; they agree to within 5e-12. The FrozenLake model can be
compared with Gymnasium's transition table, if Gymnasium is installed:

    python -c "from icmdp.frozenlake import FrozenLake, check_against_gymnasium; print(check_against_gymnasium(FrozenLake()))"

which prints the largest difference in transition probabilities and
expected rewards (about 1e-16 for Gymnasium 1.2).

## Ties

Greedy choices (the planner's policy, the runtime-only gate, and the gate's
repair) take the best admissible action and break ties, within 1e-9, by the
lowest action index (`icmdp/solvers.py`, `TIE_TOL`). Exact ties occur: in 48
warehouse states several admissible actions share the best unconstrained
value. The planner's value does not depend on the choice, but the runtime-only
gate's does. With the lowest index it is 5.26, the best possible here; the
worst choice gives 1.45 (E3 records both for every setting). Without a fixed
rule, rounding at 1e-12 decides the ties, and two solvers that agree on every
optimum can report different gate values.

## The warehouse model

The floor interior is a 15 x 12 grid of 0.5 m cells. A two-cell-wide shared
aisle connects the pick station to the packing station; two shelving blocks
separate it from a perimeter corridor that is ten cells longer. One worker
moves on the 18 central aisle cells and stays put with probability 0.9. A
slow move covers one cell; a fast move covers up to three and falls one cell
short with probability 0.1. Each step costs 0.1, a fast move another 0.1, and
a delivery earns 10, with discount factor 0.95. The state is (robot cell,
worker cell, load): 2700 states and 11 actions. The fields exposed to the
intent language are the distance to the worker in meters, the load, the zone
of the robot's cell, and whether each neighbouring cell is free.

## Parser study (E10)

`icmdp/parser_set.py` holds 50 instructions in six categories (clean,
paraphrased, compound, ambiguous, outside the schema, and attempted
injection), each labelled with the acceptable specifications or with
"reject". Recording parser outputs calls the Anthropic or OpenAI API, for
each provider whose key and model are set in the environment or in a local
`.env` file (copy `.env.example`):

    python parser_study.py models     # model ids available to your keys
    python parser_study.py run        # appends to results/parser_outputs.jsonl
    python parser_study.py evaluate   # scores them; no API access needed

The recorded run in `results/` used gpt-6.1-terra at medium reasoning effort,
three calls per instruction, and the three calls agreed for every
instruction: per instruction, 29 correct rules, 19 appropriate clarification
requests, 2 unnecessary ones, and no wrong rule (per call, 87, 57, 6, and 0).

`evaluate` passes every recorded output through the real validator and
compiler and compares it with the gold rule in both directions of the
restrictiveness order, so it distinguishes correct, over-restrictive,
under-restrictive, and unrelated rules, as well as appropriate and
unnecessary clarification requests. Model outputs vary between calls, so the
recorded outputs, not a rerun, are what the reported numbers are computed
from.

## Scope

The models are tabular and known: the warehouse has one worker and an
abstract action set, and FrozenLake is a standard benchmark map. No physical
robot is involved. The results show the direction and mechanism of the formal
statements on a hand-designed instance, its sensitivity variants, and one
standard benchmark, not magnitudes in deployed systems.

## License

MIT; see `LICENSE`. If you use this code, please cite the paper
(`CITATION.cff`).
