"""Figure 3, Panel C: Hard-negative rejection matrix across RESCODE v2 vs OLGenie, FRESCO, PhyloCSF."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    fpr = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2b"]["summary"]["fpr_by_hard_negative"]

    cats = [
        ("cis_rna", "Cis-RNA\n(n=10)"),
        ("exon1_cpg", "Exon-1 CpG\n(n=6)"),
        ("phage_prok_highgc", "High-GC\n(n=12)"),
        ("real_decoys_100", "Exon-rev\n(n=100)"),
    ]
    methods = [
        ("v2_ge10b", r"RESCODE v2 ($\geq 10$b)", PAL["rescode"]),
        ("fresco_z_ge2_33", r"FRESCO ($z\geq 2.33$)", PAL["ochre"]),
        ("phylocsf_ge15b", r"PhyloCSF ($\geq 15$b)", PAL["gamma0"]),
        ("olgenie_z_ge2_33", r"OLGenie ($z\geq 2.33$)", PAL["cis"]),
    ]

    x = np.arange(len(cats))
    w = 0.19
    for mi, (mkey, mlbl, col) in enumerate(methods):
        vals = [100.0 * float(fpr[mkey][ckey]) for ckey, _ in cats]
        offs = (mi - 1.5) * w
        ax.bar(x + offs, vals, width=w, color=col, label=mlbl)
        for xi, v in enumerate(vals):
            if v > 0 or mi == 0:
                ax.text(xi + offs, v + 2.0, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=5.0, color=PAL["ink"], fontweight="bold" if mi == 0 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cats], fontsize=5.5, color=PAL["ink"])
    ax.set_ylim(0, 138)
    ax.set_ylabel("False positive rate (%)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.0, loc="upper left", ncol=2, columnspacing=0.6, labelcolor=PAL["ink"])
