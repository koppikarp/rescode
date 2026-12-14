"""Figure 1, Panel C: Head-to-head Gate 2B benchmark (RESCODE v2 vs OLGenie, FRESCO, PhyloCSF)."""
import json
import numpy as np
from style import PAL, RES_DIR


def _roc_curve(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    thrs = np.sort(np.unique(np.concatenate([pos, neg])))[::-1]
    fpr = [0.0]
    tpr = [0.0]
    for t in thrs:
        tpr.append(float(np.mean(pos >= t)))
        fpr.append(float(np.mean(neg >= t)))
    fpr.append(1.0)
    tpr.append(1.0)
    return fpr, tpr


def draw(fig):
    ax = fig.add_subplot(111)
    g2 = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2b"]
    summ = g2["summary"]["conserved_pos_vs_hard_neg"]
    conserved_set = {"POLG", "HEXD", "PRRC2A", "PRRC2B", "SPAN1_BPT7", "SPAN1_BPP22", "C5MT_Arch1"}
    all_pos = (
        [r for r in g2["human_targets"] if r["group"] == "human_positive"]
        + [r for r in g2["phage_prok_targets"] if r["group"] in ("phage_pos", "prok_pos")]
    )
    conserved_pos = [r for r in all_pos if r.get("gene", r.get("family")) in conserved_set]
    all_neg = (
        [r for r in g2["human_targets"] if r["group"] in ("human_cis_rna", "human_exon1_cpg", "human_antisense_readthrough")]
        + [r for r in g2["phage_prok_targets"] if r["group"] in ("phage_hard_neg", "prok_hard_neg")]
    )

    def _get(key):
        return [float(r[key]) for r in conserved_pos], [float(r[key]) for r in all_neg]

    p_v2, n_v2 = _get("v2_lambda_star")
    p_ol, n_ol = _get("olgenie_z")
    p_fr, n_fr = _get("fresco_z")
    p_ph, n_ph = _get("phylocsf_bits")

    fv2, tv2 = _roc_curve(p_v2, n_v2)
    fol, tol = _roc_curve(p_ol, n_ol)
    ffr, tfr = _roc_curve(p_fr, n_fr)
    fph, tph = _roc_curve(p_ph, n_ph)

    ax.plot([0, 1], [0, 1], ":", color=PAL["rule"], lw=0.7)
    ax.plot(fph, tph, "-.", color=PAL["gamma0"], lw=1.0,
            label=f"PhyloCSF (AUC={summ['phylocsf_bits']['roc_auc']:.2f})")
    ax.plot(fol, tol, "--", color=PAL["cis"], lw=1.0,
            label=f"OLGenie (AUC={summ['olgenie_z']['roc_auc']:.2f})")
    ax.plot(ffr, tfr, ":", color=PAL["ochre"], lw=1.2,
            label=f"FRESCO (AUC={summ['fresco_z']['roc_auc']:.2f})")
    ax.plot(fv2, tv2, "-", color=PAL["rescode"], lw=1.5,
            label=f"RESCODE v2 (AUC={summ['v2_lambda_star']['roc_auc']:.2f})")

    tpr15 = float(np.mean(np.asarray(p_v2) >= 15.0))
    fpr15 = float(np.mean(np.asarray(n_v2) >= 15.0))
    ax.scatter([fpr15], [tpr15], s=22, color=PAL["rescode"], zorder=5)
    ax.annotate(
        r"$\Lambda^*\geq 15$b: 0/28 cis/CpG/GC" + "\n0/100 real decoys",
        xy=(fpr15, tpr15), xytext=(0.14, 0.72),
        fontsize=5.2, fontweight="bold", color=PAL["ink"],
        bbox=dict(facecolor=PAL["bg_box"], edgecolor="none", alpha=0.92, pad=0.6),
        arrowprops=dict(arrowstyle="->", color=PAL["rescode"], lw=0.7),
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False positive rate (34 hard negs)", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel("True positive rate (7 conserved pos.)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.2, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.2, loc="lower right", labelcolor=PAL["ink"])
