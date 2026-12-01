"""Figure 3, Panel C: Automated F0=syn / F+1=stop knockout switches in Phage P1 dmt."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["prok_phage_dual_audit"]
    sw = d["c5mtase_cohort_audit"]["p1_dmt_switches_top10"][:6]

    y = np.arange(len(sw))
    ratios = [s["codon_usage_ratio"] for s in reversed(sw)]
    lbls = [
        f"{s['change']} ({s['alt_aa_change'].split()[0]})"
        for s in reversed(sw)
    ]
    cols = [PAL["c5"] if r >= 0.5 else PAL["ochre"] for r in ratios]

    ax.barh(y, ratios, color=cols, height=0.62)
    for yi, r, s in zip(y, ratios, reversed(sw)):
        ax.text(r + 0.04, yi, f"{r:.2f}" + r"$\times$" + f" ({s['f0_aa_change'].split()[0]})",
                va="center", fontsize=5.5, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=5.8, fontfamily="monospace", color=PAL["ink"])
    ax.set_xlim(0, 2.80)
    ax.axvline(1.0, ls=":", color=PAL["rule"], lw=0.7)
    ax.set_xlabel("Host synonymous codon usage ratio (alt / ref)", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
    ax.set_title("Phage P1 dmt Frame-0-silent / +1-amber switches", fontsize=6.4, color=PAL["ink"], pad=3)
