"""Figure 4, Panel A: Genome-wide 20,919-transcript human scan vs 1:1 matched exon-reversed decoys."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g3h = json.loads((RES_DIR / "gate3_dual_sweep.json").read_text())["human"]
    tr = json.loads((RES_DIR / "gate3c_human_triage.json").read_text())["classes"]

    hits = g3h["hits_ge12b"]
    dec1 = RES_DIR / "gate3_decoys_1to1_20919.json"
    raw_decoys = json.loads(dec1.read_text())["decoy_hits_ge10b"] if dec1.exists() else g3h["decoy_hits_ge10b"]
    # Deduplicate per unique gene to match target scan
    seen_s, seen_a = set(), set()
    decoys_s, decoys_a = [], []
    for d in sorted(raw_decoys, key=lambda r: r["score"], reverse=True):
        if d["frame"] in ("+1", "+2"):
            if d["gene"] not in seen_s:
                seen_s.add(d["gene"])
                decoys_s.append(d)
        elif d["gene"] not in seen_a:
            seen_a.add(d["gene"])
            decoys_a.append(d)

    ctrl_genes = {r["gene"] for r in tr["peer_reviewed_control"]}
    lit_genes = {r["gene"] for r in tr["literature_preprint_control"]}
    prrc_genes = {r["gene"] for r in tr["prior_preprint_prrc2"]}
    novel_all = {r["gene"] for r in tr["clean_novel_human_lead"]}
    named = ctrl_genes | lit_genes | prrc_genes | novel_all

    bg_x = [h["ell_mrf_bits"] for h in hits if h["frame"] in ("+1", "+2") and h["gene"] not in named]
    bg_y = [h["lambda_star"] for h in hits if h["frame"] in ("+1", "+2") and h["gene"] not in named]
    ax.scatter(bg_x, bg_y, s=11, color=PAL["gamma0"], alpha=0.65, edgecolors="none", label="Other sense hits (isoforms/GC/ZNF)", zorder=2)

    dx = [d["ell_mrf_bits"] for d in decoys_s if d["score"] >= 12.0]
    dy = [d["score"] for d in decoys_s if d["score"] >= 12.0]
    dx_anti = [d["ell_mrf_bits"] for d in decoys_a if d["score"] >= 12.0]
    dy_anti = [d["score"] for d in decoys_a if d["score"] >= 12.0]
    ax.scatter(dx_anti, dy_anti, s=11, marker="x", color=PAL["rule"], lw=0.6, alpha=0.45, label="1:1 decoys (antisense)", zorder=3)
    ax.scatter(dx, dy, s=16, marker="x", color=PAL["ink"], lw=0.85, alpha=0.75, label="1:1 decoys (sense)", zorder=4)

    def _pts(recs):
        return [float(r["ell_mrf_bits"]) for r in recs], [float(r["lambda_star"]) for r in recs]

    px, py = _pts(tr["peer_reviewed_control"])
    ax.scatter(px, py, s=36, color=PAL["rescode"], edgecolors=PAL["ink"], linewidths=0.5, label="Peer-reviewed (HEXD, POLG, XBP1)", zorder=6)

    rx, ry = _pts(tr["prior_preprint_prrc2"])
    ax.scatter(rx, ry, s=36, color=PAL["tard"], edgecolors=PAL["ink"], linewidths=0.5, label="PRRC2A/B (prior preprint)", zorder=6)

    cx, cy = _pts(tr["literature_preprint_control"])
    ax.scatter(cx, cy, s=36, color=PAL["c5"], edgecolors=PAL["ink"], linewidths=0.5, label="CAMKK2 (Goubert et al. 2026)", zorder=6)

    nx, ny = _pts(tr["clean_novel_human_lead"])
    ax.scatter(nx, ny, s=32, color=PAL["ochre"], edgecolors=PAL["ink"], linewidths=0.5, label=f"Novel leads (n={len(nx)})", zorder=5)

    by_gene = {
        r["gene"]: r
        for r in tr["peer_reviewed_control"] + tr["literature_preprint_control"] + tr["prior_preprint_prrc2"] + tr["clean_novel_human_lead"]
    }
    rbf = max((d for d in decoys_s if d["gene"] == "RBFOX2"), key=lambda d: d["score"])
    annots = [
        ("HEXD", (3.2, 146)),
        ("HTR3D", (4.5, 86)),
        ("PRRC2A", (7.6, 70)),
        ("PRRC2B", (13.4, 52)),
        ("COL11A2", (2.6, 59)),
        ("ASXL1", (6.5, 47)),
        ("C1orf167", (4.6, 42)),
        ("CAMKK2", (5.8, 32)),
        ("XBP1", (11.0, 26)),
        ("POLG", (14.2, 39)),
        ("RBFOX2 decoy (+2)", (1.8, 102)),
    ]
    for gname, (tx, ty) in annots:
        if gname.startswith("RBFOX2"):
            x0, y0 = float(rbf["ell_mrf_bits"]), float(rbf["score"])
        else:
            r = by_gene[gname]
            x0, y0 = float(r["ell_mrf_bits"]), float(r["lambda_star"])
        ax.annotate(gname, xy=(x0, y0), xytext=(tx, ty), fontsize=5.1, color=PAL["ink"],
                    fontweight="bold" if gname in ("HEXD", "POLG", "XBP1", "HTR3D", "PRRC2A", "PRRC2B") else "normal",
                    arrowprops=dict(arrowstyle="-", color=PAL["ink"], lw=0.45, shrinkA=0, shrinkB=2))

    ax.axhline(17.0, ls="--", color=PAL["rescode"], lw=0.8)
    ax.text(14.0, 20.0, "Composite gate\n" + r"$\Lambda^*\geq 17$b ($z\geq 1.75$)", fontsize=5.2, fontweight="bold", color=PAL["ink"])

    ax.set_xlim(-0.5, 21.5)
    ax.set_ylim(8, 165)
    ax.set_xlabel(r"Theorem 1 dinucleotide-MRF stop surprise $\ell_{\mathrm{MRF}}$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel(r"Adversarial composite margin $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.0, loc="upper right", ncol=2, columnspacing=0.6, labelcolor=PAL["ink"])
