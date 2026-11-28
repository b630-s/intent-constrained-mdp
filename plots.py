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

# One color per method across every figure (categorical slots 1-4 of the
# validated reference palette), plus a marker/dash so print in gray works.
STYLE = {
    "icmdp":   dict(color="#2a78d6", marker="o", ls="-"),
    "gate":    dict(color="#eb6834", marker="s", ls="--"),
    "penalty": dict(color="#1baf7a", marker="^", ls="-."),
    "none":    dict(color="#eda100", marker="D", ls=":"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
COL_W = 3.45  # inches


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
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
    line(ax, lam, [p["Cviol"] for p in pts], "penalty", "penalized optimum", every=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"penalty weight $\lambda$")
    ax.set_ylabel("disc. violations")
    ref(ax, x=d["threshold"])
    ax.text(d["threshold"] * 0.8, ax.get_ylim()[1] * 0.5, r"$\Delta/(1-\gamma)$",
            ha="right", va="center", fontsize=7, color=MUTED)
    if "lambda_critical" in d:
        ax.axvline(d["lambda_critical"], color=INK, lw=0.8)
        ax.text(d["lambda_critical"] * 1.25, ax.get_ylim()[1] * 0.92, r"$\lambda_I^*$",
                ha="left", va="top", fontsize=7, color=INK)
    panel_label(ax, "(a)")
    ax = axs[1]
    line(ax, lam, [p["V"] for p in pts], "penalty", "penalized optimum", every=3)
    ref(ax, y=d["VI_star"])
    ax.text(lam[0], d["VI_star"] + 0.15, r"$V_I^*$", va="bottom", fontsize=7, color=MUTED)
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
    line(ax, p, [q["Vgate"] for q in d["points"]], "gate", r"runtime-only gate $V^{\mathrm{gate}}$")
    ax.set_xlabel(r"worker stay probability $p_{\mathrm{stay}}$")
    ax.set_ylabel(r"return $V(\rho)$")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_gap.pdf")
    plt.close(fig)


def fig_updates():
    d = load("e4_updates")
    c = d["convergence"]["tighten"]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    k = np.arange(len(c["err_warm"]))
    kc = np.arange(len(c["err_cold"]))
    line(ax, kc, c["err_cold"], "none", "cold start", every=100, markersize=3)
    line(ax, k, c["err_warm"], "icmdp", r"warm start", every=100, markersize=3)
    ax.plot(k, c["bound"], color=MUTED, lw=0.8, ls=(0, (2, 2)), label="bound")
    ax.set_yscale("log")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\|V_k-V^*_{2}\|_\infty$")
    ax.set_ylim(top=1e4)
    ax.legend(loc="upper right", fontsize=6.5, handlelength=1.6, borderaxespad=0.2)
    panel_label(ax, "(a)")
    ax = axs[1]
    life = load("e9_lifecycle")
    A = life["scenarios"]["A_tighten"]
    t1, L, T = life["t1"], life["latency"], life["T"]
    lo, hi = t1 - 40, t1 + L + 60
    t = np.arange(T)[lo:hi]
    ax.axvspan(t1, t1 + L, color=GRID, alpha=0.9, lw=0)
    for arm, key, lab in (("no_gate", "none", "no gate (rule waits for replanning)"),
                          ("gate", "icmdp", "gate (rule enforced at next decision)")):
        v = np.array(A[arm]["series"]["violation"])[lo:hi]
        ax.plot(t, v, color=STYLE[key]["color"], ls=STYLE[key]["ls"], label=lab)
    ax.axvline(t1, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("decision step $t$")
    ax.set_ylabel("violation rate")
    ax.set_ylim(-0.02, 0.62)
    ax.set_xticks([t1, t1 + L])
    ax.set_xticklabels([r"$t_{\mathrm{r}}$", r"$t_{\mathrm{o}}$"])
    ax.legend(loc="upper center", fontsize=6, handlelength=1.6, ncol=1,
              bbox_to_anchor=(0.5, 1.04))
    panel_label(ax, "(b)")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_updates.pdf")
    plt.close(fig)


def fig_noise():
    d = load("e5_noise")
    x = np.array([p["radius_m"] for p in d["points"]])
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    series = (("point", "none", "point-estimate mask"),
              ("robust", "gate", "robust gate only"),
              ("robust_planned", "icmdp", "robust plan + gate"))
    for metric, ax, ylab, lab in (("viol_rate", axs[0], "violation rate", "(a)"),
                                  ("deliv_per_1000", axs[1], "deliveries / 1000 steps", "(b)")):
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
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.5,
               handlelength=1.8, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(FIG / "fig_noise.pdf")
    plt.close(fig)


def fig_qlearning():
    if not (RES / "e7_qlearning.json").exists():
        return
    d = load("e7_qlearning")
    every = d["every"]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    # two penalties share the penalty hue; the weaker one is dotted with a
    # hollow marker so the pair stays distinct in gray print
    weak = dict(ls=":", marker="v", mfc="white")
    names = [("masked", "icmdp", "masked", {})]
    for i, lam in enumerate(d["lambdas"]):
        names.append((f"penalty_{lam:g}", "penalty", rf"penalty $\lambda={lam:g}$",
                      weak if i == 0 and len(d["lambdas"]) > 1 else {}))
    names.append(("unconstrained", "none", "unconstrained", {}))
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
    top = max(l.get_ydata().max() for l in axs[0].lines)
    axs[0].set_ylim(-0.04 * top, 1.75 * top)   # headroom for the legend
    axs[0].legend(loc="upper left", fontsize=6.5, handlelength=1.8)
    panel_label(axs[0], "(a)")
    panel_label(axs[1], "(b)")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_qlearning.pdf")
    plt.close(fig)


def main():
    setup()
    for f in (fig_penalty, fig_gap, fig_updates, fig_noise, fig_qlearning):
        f()
        print("figure", f.__name__)


if __name__ == "__main__":
    main()
