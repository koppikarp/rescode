"""Figure 4, Panel C: Real-data exon-reversed empirical decoy FDR & 20,919-transcript curation funnel."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    tr = json.loads((RES_DIR / "gate3c_human_triage.json").read_text())
    cls = tr["classes"]

    cats = [
        ("Swiss-Prot\niso./readthr.", len(cls["sprot_isoform_or_readthrough"]), PAL["gamma0"]),
        ("Clean novel\n(non-rep.)", len(cls["clean_novel_human_lead"]) - 3, PAL["ochre"]),
        ("Repeat-flag.\nnovel (REST*)", 2, PAL["c5"]),
        ("Goubert 2026\n(CAMKK2)", 1, PAL["c5"]),
        ("PRRC2A/B\ncase study", len(cls["prior_preprint_prrc2"]), PAL["tard"]),
        ("Peer-reviewed\n(HEXD, POLG)", len(cls["peer_reviewed_control"]), PAL["rescode"]),
        ("ZNF/repeat/\nCpG excl.", len(cls["repeat_or_znf"]) + len(cls["high_gc_or_exon1_cpg"]), PAL["gamma0"]),
        ("Real decoys\n(of 1,000)", 0, PAL["cis"]),
    ]

    x = np.arange(len(cats))
    vals = [c[1] for c in cats]
    cols = [c[2] for c in cats]

    ax.bar(x, vals, color=cols, width=0.62)
    for xi, (lbl, v, col) in enumerate(cats):
        ax.text(xi, v + 0.8, f"{v}", ha="center", va="bottom", fontsize=5.6,
                fontweight="bold" if v > 0 else "bold", color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=5.0, rotation=24, ha="right", color=PAL["ink"])
    ax.set_ylim(0, 48)
    ax.set_ylabel("Loci passing calibrated gate", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.set_title(
        r"Human sense triage ($\Lambda^*\geq 17$b, $\ell_{\mathrm{MRF}}\geq 1.5$b, $z_{\mathrm{blk}}\geq 1.75$)",
        fontsize=5.5, color=PAL["ink"], pad=3,
    )
