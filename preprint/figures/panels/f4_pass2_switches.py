"""Figure 4, Panel C: Exact 20,919-transcript curation triage (partition sum == N_cohort)."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    tr = json.loads((RES_DIR / "gate3c_human_triage.json").read_text())
    cls = tr["classes"]
    fdr17 = next(r for r in tr["fdr_tables"]["sense_composite_z175"] if r["threshold_bits"] == 17.0)

    cats = [
        ("Swiss-Prot\niso./readthr.", len(cls["sprot_isoform_or_readthrough"]), PAL["gamma0"]),
        ("Novel leads\n(unadj. exp.)", len(cls["clean_novel_human_lead"]), PAL["ochre"]),
        ("ZNF / repeat\n(non-SProt)", len(cls["repeat_or_znf"]), PAL["gamma0"]),
        ("High-GC /\nExon-1 CpG", len(cls["high_gc_or_exon1_cpg"]), PAL["gamma0"]),
        ("PRRC2A/B\ncase study", len(cls["prior_preprint_prrc2"]), PAL["tard"]),
        ("Peer-reviewed\n(HEXD, POLG, XBP1)", len(cls["peer_reviewed_control"]), PAL["rescode"]),
        ("Goubert 2026\n(CAMKK2)", len(cls["literature_preprint_control"]), PAL["c5"]),
    ]
    assert sum(c[1] for c in cats) == int(tr["n_cohort_total"]), "Triage bars must equal exact cohort total"

    cats_plot = cats + [("Sense decoys\n(1:1 matched)", int(fdr17["n_decoy_hits"]), PAL["cis"])]

    x = np.arange(len(cats_plot))
    vals = [c[1] for c in cats_plot]
    cols = [c[2] for c in cats_plot]

    ax.bar(x, vals, color=cols, width=0.62)
    for xi, (lbl, v, col) in enumerate(cats_plot):
        ax.text(xi, v + 0.8, f"{v}", ha="center", va="bottom", fontsize=5.6,
                fontweight="bold", color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats_plot], fontsize=5.0, rotation=24, ha="right", color=PAL["ink"])
    ax.set_ylim(0, max(vals) + 10)
    ax.set_ylabel("Unique genes passing gate", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.set_title(
        f"Human sense triage (N={tr['n_cohort_total']}; " + r"$\Lambda^*\geq 17$b, $z_{\mathrm{blk}}\geq 1.75$)",
        fontsize=5.5, color=PAL["ink"], pad=3,
    )
