"""Figures for the paper, made from results/*.json.
Output: figures/*.pdf at the repository root (IEEE single-column width)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"

# One color per concept, the same in every figure, and no color reused for a
# different concept (Okabe-Ito hues plus a few distinct extras); each concept
# also has its own marker and dash so the figures read in gray print.
#   icmdp        rule in the planner or learner (ICMDP policy, masked
#                learning, robust planning), behind the gate
#   runtime      gate repairing a plan that does not see the restriction
#                (runtime-only gate; robust gate behind the exact-state plan)
#   point        gate evaluated at the point estimate
#   nogate       ICMDP proposal executed without the gate
#   unconstrained  no restriction at all
#   pen_low / pen_mid / pen_safe   penalized reward, lambda below lambda*,
#                above it, and above Delta/(1-gamma); pen_mid is also the
#                penalty sweep of Fig. 2
#   lagrangian   primal-dual (Lagrangian) learner
#   warm / cold  value iteration started from the old optimum / from zero
STYLE = {
    "icmdp":         dict(color="#0072B2", marker="o", ls="-"),
    "runtime":       dict(color="#D55E00", marker="s", ls="--"),
    "point":         dict(color="#E69F00", marker="D", ls=":"),
    "nogate":        dict(color="#CC79A7", marker="x", ls=(0, (4, 1.5))),
    "unconstrained": dict(color="#000000", marker="P", ls=":"),
    "pen_low":       dict(color="#7FCDBB", marker="v", ls=":", mfc="white"),
    "pen_mid":       dict(color="#009E73", marker="^", ls="-."),
    "pen_safe":      dict(color="#00513A", marker="<", ls=(0, (6, 2))),
    "lagrangian":    dict(color="#8C510A", marker=">", ls=(0, (3, 1, 1, 1))),
    "warm":          dict(color="#6A3D9A", marker="o", ls="-"),
    "cold":          dict(color="#999933", marker="s", ls="--"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COL_W = 3.45  # inches


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.4, "lines.markersize": 3.5,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })
    FIG.mkdir(exist_ok=True)


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def line(ax, x, y, key, label, every=1, **kw):
    st = {**STYLE[key], **kw}
    ax.plot(x, y, label=label, markevery=every, **st)


def ref(ax, y=None, x=None, text=None, **kw):
    kw = {"color": MUTED, "lw": 0.8, "ls": (0, (2, 2)), **kw}
    if y is not None:
        ax.axhline(y, **kw)
    if x is not None:
        ax.axvline(x, **kw)


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=8, color=INK)


# ---------------------------------------------------------------------------
def fig_penalty():
    d = load("e2_penalty")
    pts = d["points"][1:]  # log axis: skip lambda = 0
    lam = np.array([p["lambda"] for p in pts])
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.55))
    ax = axs[0]
    line(ax, lam, [p["Cviol"] for p in pts], "pen_mid", "penalized optimum", every=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"penalty weight $\lambda$")
    ax.set_ylabel("disc. violations")
    ref(ax, x=d["threshold"])
    ax.text(d["threshold"] * 0.8, ax.get_ylim()[1] * 0.5, r"$\Delta/(1-\gamma)$",
            ha="right", va="center", fontsize=8, color=MUTED)
    if "lambda_critical" in d:
        ax.axvline(d["lambda_critical"], color=INK, lw=0.8)
        ax.text(d["lambda_critical"] * 1.25, ax.get_ylim()[1] * 0.92, r"$\lambda_I^*$",
                ha="left", va="top", fontsize=8, color=INK)
    panel_label(ax, "(a)")
    ax = axs[1]
    line(ax, lam, [p["V"] for p in pts], "pen_mid", "penalized optimum", every=3)
    ref(ax, y=d["VI_star"])
    ax.text(lam[0], d["VI_star"] + 0.15, r"$V_I^*$", va="bottom", fontsize=8, color=MUTED)
    ref(ax, x=d["threshold"])
    if "lambda_critical" in d:
        ax.axvline(d["lambda_critical"], color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"penalty weight $\lambda$")
    ax.set_ylabel(r"return $V(\rho)$")
    panel_label(ax, "(b)")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "fig_penalty.pdf")
    plt.close(fig)


def fig_gap():
    d = load("e3_gap")
    p = np.array([q["p_stay"] for q in d["points"]])
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    line(ax, p, [q["VI"] for q in d["points"]], "icmdp", r"ICMDP optimum $V_I^*$")
    line(ax, p, [q["Vgate"] for q in d["points"]], "runtime", r"runtime-only gate $V^{\mathrm{gate}}$")
    ax.set_xlabel(r"worker stay probability $p_{\mathrm{stay}}$")
    ax.set_ylabel(r"return $V(\rho)$")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_gap.pdf")
    plt.close(fig)


def fig_updates():
    d = load("e4_updates")
    c = d["convergence"]["tighten"]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    ew, ec = np.array(c["err_warm"]), np.array(c["err_cold"])
    k, kc = np.arange(len(ew)), np.arange(len(ec))
    line(ax, kc, ec, "cold", r"cold (below, $k\geq1$)", every=100, markersize=3)
    line(ax, k, ew, "warm", "warm (above)", every=100, markersize=3)
    ax.plot(k, c["bound"], color=MUTED, lw=0.8, ls=(0, (1, 1.5)), label="bound")
    # the warm start shifts the error curve; it does not steepen it
    lvl = 1e-3
    kw_, kc_ = int(np.argmax(ew <= lvl)), int(np.argmax(ec <= lvl))
    ax.annotate("", xy=(kw_, lvl), xytext=(kc_, lvl),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(kc_ + 10, lvl, f"{kc_ - kw_} it.", ha="left", va="center",
            fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\|V_k-V^*_{I_2}\|_\infty$")
    ax.set_ylim(1e-7, 1e7)   # headroom above the curves for the legend
    ax.set_yticks([1e-6, 1e-3, 1e0, 1e3])
    ax.legend(loc="upper right", fontsize=7, handlelength=1.1, borderaxespad=0.0, handletextpad=0.4,
              labelspacing=0.2)
    panel_label(ax, "(a)")
    ax = axs[1]
    life = load("e9_lifecycle")
    A = life["scenarios"]["A_tighten"]
    t1, L, T = life["t1"], life["latency"], life["T"]
    lo, hi = t1 - 40, t1 + L + 60
    t = np.arange(T)[lo:hi]
    ax.axvspan(t1, t1 + L, color=GRID, alpha=0.9, lw=0)
    for arm, key, lab in (("no_gate", "nogate", "no gate"),
                          ("gate", "icmdp", "gate")):
        v = np.array(A[arm]["series"]["violation"])[lo:hi]
        ax.plot(t, v, color=STYLE[key]["color"], ls=STYLE[key]["ls"], label=lab)
    ax.axvline(t1, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("decision step $t$")
    ax.set_ylabel("violation rate")
    ax.set_ylim(-0.02, 0.62)
    ax.set_xticks([t1, t1 + L])
    ax.set_xticklabels([r"$t_{\mathrm{r}}$", r"$t_{\mathrm{o}}$"])
    ax.legend(loc="upper right", fontsize=8, handlelength=1.6, borderaxespad=0.2)
    panel_label(ax, "(b)")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_updates.pdf")
    plt.close(fig)


def fig_noise():
    d = load("e5_noise")
    x = np.array([p["radius_m"] for p in d["points"]])
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    series = (("point", "point", "point-estimate gate"),
              ("robust", "runtime", "robust gate only"),
              ("robust_planned", "icmdp", "robust plan + gate"))
    for metric, ax, ylab, lab in (("viol_rate", axs[0], "violation rate", "(a)"),
                                  ("deliv_per_1000", axs[1], "deliveries / 1000", "(b)")):
        for mode, key, name in series:
            m = np.array([p[mode][metric][0] for p in d["points"]])
            e = np.array([p[mode][metric][1] for p in d["points"]])
            line(ax, x, m, key, name)
            ax.fill_between(x, m - 1.96 * e, m + 1.96 * e, color=STYLE[key]["color"], alpha=0.15, lw=0)
        ax.set_xlabel("certified error bound $e$ (m)")
        ax.set_ylabel(ylab)
        panel_label(ax, lab)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               handlelength=1.8, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(FIG / "fig_noise.pdf")
    plt.close(fig)


def fig_qlearning():
    if not (RES / "e7_qlearning.json").exists():
        return
    d = load("e7_qlearning")
    every = d["every"]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 2.0))
    pen_keys = ("pen_low", "pen_mid", "pen_safe")
    names = [("masked", "icmdp", "masked", {})]
    for lam, key in zip(d["lambdas"], pen_keys):
        names.append((f"penalty_{lam:g}", key, rf"$\lambda={lam:g}$", {}))
    if "lagrangian" in d["variants"]:
        names.append(("lagrangian", "lagrangian", "Lagrangian", {}))
    names.append(("unconstrained", "unconstrained", "unconstrained", {}))

    # learners whose curves coincide (same violations and returns in every
    # seed and checkpoint) are drawn once, with a combined label
    def curves(var):
        runs = d["variants"][var]
        return (np.array([r["cum_viol"] for r in runs]),
                np.array([[c[1] for c in r["checkpoints"]] for r in runs]))
    merged, i = [], 0
    while i < len(names):
        var, key, lab, kw = names[i]
        same = [n for n in names[i + 1:] if all(
            np.array_equal(x, y) for x, y in zip(curves(var), curves(n[0])))]
        if same:
            lab = ", ".join([lab] + [n[2] for n in same])
            names = [n for n in names if n not in same]
        merged.append((var, key, lab, kw))
        i += 1
    names = merged
    for var, key, lab, kw in names:
        runs = d["variants"][var]
        cv = np.array([r["cum_viol"] for r in runs])
        steps = every * np.arange(1, cv.shape[1] + 1) / 1e3
        line(axs[0], steps, cv.mean(0) / 1e3, key, lab, every=4, **kw)
        V = np.array([[c[1] for c in r["checkpoints"]] for r in runs])
        line(axs[1], steps, V.mean(0), key, lab, every=4, **kw)
        axs[1].fill_between(steps, V.min(0), V.max(0), color=STYLE[key]["color"], alpha=0.15, lw=0)
    ref(axs[1], y=d["VI_star"], label=r"$V_I^*$")
    axs[1].legend(handles=[axs[1].lines[-1]], loc="lower right", handlelength=1.6)
    axs[0].set_xlabel(r"training steps ($\times10^3$)")
    axs[0].set_ylabel(r"cum. violations ($\times10^3$)")
    axs[1].set_xlabel(r"training steps ($\times10^3$)")
    axs[1].set_ylabel(r"greedy return $V(\rho)$")
    panel_label(axs[0], "(a)")
    panel_label(axs[1], "(b)")
    fig.tight_layout(w_pad=0.8, rect=(0, 0.17, 1, 1))
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8,
               handlelength=2.0, columnspacing=1.5, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(FIG / "fig_qlearning.pdf")
    plt.close(fig)


def main():
    setup()
    for f in (fig_penalty, fig_gap, fig_updates, fig_noise, fig_qlearning):
        f()
        print("figure", f.__name__)


if __name__ == "__main__":
    main()
