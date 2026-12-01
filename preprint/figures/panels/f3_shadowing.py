"""Figure 3, Panel B: Conditioned Shadowing Theorem on 26 Arch-1 C5-MTases & 80 stress runs."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())
    c5 = d["prok_phage_dual_audit"]["c5mtase_cohort_audit"]
    shad = d["synthetic_calibration"]["shadowing_stress"]

    groups = [
        ("C5-MTase\n+1 frame", c5["arch1_median_obs_p1"], c5["arch1_median_exp_p1"], None),
        ("C5-MTase\n-0 shadow", c5["arch1_median_obs_m0"], c5["arch1_median_uncond_exp_m0"], c5["arch1_median_cond_exp_m0"]),
        ("Control\n+1 frame", c5["ctrl_median_obs_p1"], c5["ctrl_median_exp_p1"], None),
        (r"80$\times$ Sim +1" + "\n-0 shadow", shad["median_obs_m0_stops"], shad["median_uncond_exp_m0_stops"], shad["median_cond_exp_m0_stops"]),
    ]

    x = np.arange(len(groups))
    w = 0.25
    obs = [g[1] for g in groups]
    uncond = [g[2] for g in groups]

    ax.bar(x - w / 2, obs, width=w, color=PAL["c5"], label="Observed stops")
    ax.bar(x + w / 2, uncond, width=w, color=PAL["gamma0"], label=r"Uncond. $E_0[S]$")

    for xi, (lbl, o, u, c_exp) in enumerate(groups):
        ax.text(xi - w / 2, o + 0.25, f"{o:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PAL["ink"])
        ax.text(xi + w / 2, u + 0.25, f"{u:.1f}", ha="center", va="bottom", fontsize=5.6, color=PAL["ink"])
        if c_exp is not None:
            ax.scatter([xi], [c_exp], marker="D", s=26, color=PAL["tard"], zorder=5,
                       label=r"Cond. $E_0[S \mid S_{+1}]$" if xi == 1 else None)
            y_lbl = 6.2 if xi == 1 else 5.6
            ax.annotate(
                f"Cond: {c_exp:.2f}",
                xy=(xi, c_exp), xytext=(xi, y_lbl),
                ha="center", va="bottom",
                fontsize=5.6, color=PAL["ink"], fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=PAL["tard"], lw=0.75, shrinkA=0, shrinkB=2),
            )

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=5.8, color=PAL["ink"])
    ax.set_ylim(0, 12.8)
    ax.set_ylabel("Median stop codons / locus", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.6, loc="upper left", labelcolor=PAL["ink"])
