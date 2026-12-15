"""Figure 3, Panel C: Hard-negative rejection matrix across RESCODE v2.1 vs real OLGenie.pl & Z_4D."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g2b = json.loads((RES_DIR / "gate2_v21_benchmarks.json").read_text())["gate2b"]["summary"]
    fpr = g2b["fpr_by_hard_negative_class"]
    dec = g2b["decoy_stats"]

    cats = [
        ("hard_neg_cis_rna", f"Cis-RNA\n(n={fpr['hard_neg_cis_rna']['n']})"),
        ("hard_neg_exon1_cpg", f"Exon-1 CpG\n(n={fpr['hard_neg_exon1_cpg']['n']})"),
        ("high_gc", "High-GC\n(n=12)"),
        ("decoys", "Exon-rev\n(n=100)"),
    ]

    # Combine phage (n=5) and prok (n=7) high-GC hard negs cleanly
    highgc_v21 = (fpr["hard_neg_phage"]["v21_ge12b"] * 5 + fpr["hard_neg_prok"]["v21_ge12b"] * 7) / 12.0
    highgc_z4d = (fpr["hard_neg_phage"]["z4d_z2_33"] * 5 + fpr["hard_neg_prok"]["z4d_z2_33"] * 7) / 12.0
    highgc_olg = (fpr["hard_neg_phage"]["olgenie_z2_33"] * 5 + fpr["hard_neg_prok"]["olgenie_z2_33"] * 7) / 12.0

    data = {
        "v21": {
            "hard_neg_cis_rna": fpr["hard_neg_cis_rna"]["v21_ge12b"],
            "hard_neg_exon1_cpg": fpr["hard_neg_exon1_cpg"]["v21_ge12b"],
            "high_gc": highgc_v21,
            "decoys": dec["v21_fpr_12b"],
        },
        "z4d": {
            "hard_neg_cis_rna": fpr["hard_neg_cis_rna"]["z4d_z2_33"],
            "hard_neg_exon1_cpg": fpr["hard_neg_exon1_cpg"]["z4d_z2_33"],
            "high_gc": highgc_z4d,
            "decoys": dec["z_4d_fpr_z2_33"],
        },
        "olg": {
            "hard_neg_cis_rna": fpr["hard_neg_cis_rna"]["olgenie_z2_33"],
            "hard_neg_exon1_cpg": fpr["hard_neg_exon1_cpg"]["olgenie_z2_33"],
            "high_gc": highgc_olg,
            "decoys": dec["olgenie_fpr_z2_33"],
        },
    }

    methods = [
        ("v21", r"RESCODE ($\geq 12$b)", PAL["rescode"]),
        ("z4d", r"$Z_{\mathrm{4D}}$ ($z\geq 2.33$)", PAL["ochre"]),
        ("olg", r"OLGenie.pl ($z\geq 2.33$)", PAL["cis"]),
    ]

    x = np.arange(len(cats))
    w = 0.25
    for mi, (mkey, mlbl, col) in enumerate(methods):
        vals = [100.0 * float(data[mkey][ckey]) for ckey, _ in cats]
        offs = (mi - 1.0) * w
        ax.bar(x + offs, vals, width=w, color=col, label=mlbl)
        for xi, v in enumerate(vals):
            if v > 0 or mi == 0:
                ax.text(xi + offs, v + 2.0, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=5.2, color=PAL["ink"], fontweight="bold" if mi == 0 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cats], fontsize=5.5, color=PAL["ink"])
    ax.set_ylim(0, 128)
    ax.set_ylabel("False positive rate (%)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.2, loc="upper left", labelcolor=PAL["ink"])
