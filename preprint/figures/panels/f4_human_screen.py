"""Figure 4, Panel A: Genome-wide 20,919-transcript human scan vs 1,000 real exon-reversed decoys."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g3h = json.loads((RES_DIR / "gate3_dual_sweep.json").read_text())["human"]
    tr = json.loads((RES_DIR / "gate3c_human_triage.json").read_text())["classes"]

    hits = g3h["hits_ge12b"]
    decoys = g3h["decoy_hits_ge10b"]

    # Background sense hits that did not pass or other classes (gray)
    # Highlight: Peer-reviewed (blue), Goubert 2026 CAMKK2 (green), PRRC2A/B (red), Clean novel leads (orange), Decoys (black x)
    ctrl_genes = {r["gene"] for r in tr["peer_reviewed_control"]}
    prrc_genes = {r["gene"] for r in tr["prior_preprint_prrc2"]}
    novel_all = {r["gene"] for r in tr["clean_novel_human_lead"]} - {"CAMKK2"}

    # Plot all sense hits >= 12b in light gray
    bg_x = [h["ell_mrf_bits"] for h in hits if h["frame"] in ("+1", "+2") and h["gene"] not in (ctrl_genes | prrc_genes | novel_all | {"CAMKK2"})]
    bg_y = [h["lambda_star"] for h in hits if h["frame"] in ("+1", "+2") and h["gene"] not in (ctrl_genes | prrc_genes | novel_all | {"CAMKK2"})]
    ax.scatter(bg_x, bg_y, s=11, color=PAL["gamma0"], alpha=0.65, edgecolors="none", label="Other sense hits (isoforms/GC/ZNF)", zorder=2)

    # Decoys >= 10b
    dx = [d["ell_mrf_bits"] for d in decoys if d["frame"] in ("+1", "+2")]
    dy = [d["score"] for d in decoys if d["frame"] in ("+1", "+2")]
    dx_anti = [d["ell_mrf_bits"] for d in decoys if d["frame"] not in ("+1", "+2")]
    dy_anti = [d["score"] for d in decoys if d["frame"] not in ("+1", "+2")]
    ax.scatter(dx_anti, dy_anti, s=18, marker="x", color=PAL["rule"], lw=0.8, label="Real decoys (antisense)", zorder=3)
    ax.scatter(dx, dy, s=24, marker="x", color=PAL["ink"], lw=1.0, label="Real decoys (sense)", zorder=4)

    def _pts(recs):
        return [float(r["ell_mrf_bits"]) for r in recs], [float(r["lambda_star"]) for r in recs]

    px, py = _pts(tr["peer_reviewed_control"])
    ax.scatter(px, py, s=36, color=PAL["rescode"], edgecolors=PAL["ink"], linewidths=0.5, label="Peer-reviewed (HEXD, POLG)", zorder=6)

    rx, ry = _pts(tr["prior_preprint_prrc2"])
    ax.scatter(rx, ry, s=36, color=PAL["tard"], edgecolors=PAL["ink"], linewidths=0.5, label="PRRC2A/B (prior preprint)", zorder=6)

    cam_recs = [r for r in tr["clean_novel_human_lead"] if r["gene"] == "CAMKK2"]
    cx, cy = _pts(cam_recs)
    ax.scatter(cx, cy, s=36, color=PAL["c5"], edgecolors=PAL["ink"], linewidths=0.5, label="CAMKK2 (Goubert et al. 2026)", zorder=6)

    nov_recs = [r for r in tr["clean_novel_human_lead"] if r["gene"] != "CAMKK2"]
    nx, ny = _pts(nov_recs)
    ax.scatter(nx, ny, s=32, color=PAL["ochre"], edgecolors=PAL["ink"], linewidths=0.5, label="Clean novel human leads (n=16)", zorder=5)

    # Label key points cleanly without crowding
    annots = [
        ("HEXD", 1.39, 143.04, (2.2, 147)),
        ("HTR3D", 14.3, 79.84, (4.3, 93)),
        ("PRRC2A", 10.86, 59.95, (7.8, 66)),
        ("PRRC2B", 11.82, 54.05, (13.8, 50)),
        ("REST (rep.)", 8.9, 58.71, (5.2, 74)),
        ("C1orf167", 7.1, 46.14, (4.8, 52)),
        ("MRPL24", 4.6, 38.51, (3.2, 43)),
        ("CAMKK2", 6.2, 32.63, (6.5, 36)),
        ("POLG", 12.5, 32.18, (13.6, 36)),
        ("PDGFD", 7.2, 26.36, (7.6, 26)),
        ("RBFOX2 decoy (+2)", 0.32, 77.44, (1.2, 102)),
    ]
    # Look up exact coords for named points
    by_gene = {r["gene"]: r for r in tr["peer_reviewed_control"] + tr["prior_preprint_prrc2"] + tr["clean_novel_human_lead"]}
    for gname, _, _, (tx, ty) in annots:
        if gname.startswith("RBFOX2"):
            x0, y0 = 0.322, 77.439
        else:
            gk = gname.split()[0]
            r = by_gene[gk]
            x0, y0 = float(r["ell_mrf_bits"]), float(r["lambda_star"])
        ax.annotate(gname, xy=(x0, y0), xytext=(tx, ty), fontsize=5.1, color=PAL["ink"],
                    fontweight="bold" if gname in ("HEXD", "POLG", "HTR3D", "PRRC2A", "PRRC2B", "PDGFD") else "normal",
                    arrowprops=dict(arrowstyle="-", color=PAL["ink"], lw=0.45, shrinkA=0, shrinkB=2))

    ax.axvline(1.5, ls="--", color=PAL["rescode"], lw=0.8)
    ax.axhline(17.0, ls="--", color=PAL["rescode"], lw=0.8)
    ax.text(1.75, 118, "Calibrated gate:\n0/1,000 decoys", fontsize=5.4, fontweight="bold", color=PAL["ink"])

    ax.set_xlim(-0.5, 21.5)
    ax.set_ylim(8, 165)
    ax.set_xlabel(r"Theorem 1 dinucleotide-MRF stop surprise $\ell_{\mathrm{MRF}}$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel(r"Adversarial composite margin $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.1, loc="upper right", ncol=2, columnspacing=0.6, labelcolor=PAL["ink"])
