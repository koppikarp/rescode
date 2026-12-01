"""Figure 4, Panel A: Genome-wide human 100-vertebrate RESCODE Lambda* across controls and novel leads."""
import json
import numpy as np
import matplotlib.patches as mpatches
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["human_100way_audit"]
    nc = d["named_controls"]
    hc = d["high_complexity_d4d_leads"]

    micro = d["novel_microproteins_35_49aa"]

    picked = []
    seen = set()

    def add_item(lbl, rec, cat):
        if lbl in seen:
            return
        seen.add(lbl)
        picked.append((lbl, rec["lambda_star"], rec["delta_4d"], cat, rec["frame"], rec["len_aa"]))

    for g in ("PRRC2B", "PRRC2A"):
        add_item(g, nc[g], "prrc2")
    for g in ("ZNF781", "ENSG00000286098"):
        for r in hc:
            if r["gene"] == g:
                add_item(f"{g} (iso)" if g != "ENSG00000286098" else "ENSG..286098 (iso)", r, "isoform")
                break
    for g in ("CCNI", "CKAP2", "CAMK4", "KATNAL1", "S100PBP", "PLEKHA1"):
        for r in list(hc) + list(micro):
            if r["gene"] == g:
                add_item(g, r, "novel")
                break
    for r in hc:
        if r.get("known_human_sprot"):
            sname = r["sprot_match"]["sseqid"].split("|")[-1].split("_")[0]
            if sname in ("LFTY1", "XBP1", "HEXD"):
                add_item(f"{sname} (known)", r, "known")
    for g, lbl in (
        ("NOVA1", "NOVA1 (cis)"),
        ("GRIA2", "GRIA2 (edit)"),
        ("TAOK3", "TAOK3 (bias)"),
        ("TRA2B", "TRA2B (cis)"),
        ("PRRC2C_paralog_span", "PRRC2C (ctrl)"),
        ("SRSF3", "SRSF3 (cis)"),
    ):
        if g in nc:
            add_item(lbl, nc[g], "ctrl")

    picked.sort(key=lambda x: x[1], reverse=True)
    x = np.arange(len(picked))
    vals = [p[1] for p in picked]
    cat_col = {
        "prrc2": PAL["tard"],
        "novel": PAL["ochre"],
        "isoform": PAL["plum"],
        "known": PAL["rescode"],
        "ctrl": PAL["gamma0"],
    }
    cols = [cat_col[p[3]] for p in picked]

    ax.bar(x, vals, color=cols, width=0.66)
    ax.axhline(0, color=PAL["ink"], lw=0.6)
    ax.axhline(15, ls="--", color=PAL["rule"], lw=0.7)

    for xi, (lbl, v, d4d, cat, fr, laa) in enumerate(picked):
        if v >= 0:
            y_pos = max(v + 6, 17.5 if v < 10 else v + 6)
            ax.text(xi, y_pos, f"{v:.0f}", ha="center", va="bottom", fontsize=5.3, color=PAL["ink"],
                    fontweight="bold" if cat in ("prrc2", "novel", "isoform") else "normal")
        else:
            ax.text(xi, v - 6, f"{v:.1f}", ha="center", va="top", fontsize=5.3, color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([f"{p[0]}\n({p[4]},{p[5]}aa)" for p in picked],
                       fontsize=5.2, rotation=32, ha="right", color=PAL["ink"])
    ax.set_ylim(-28, 325)
    ax.set_ylabel(r"Adversarial MDL $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])

    handles = [
        mpatches.Patch(fc=PAL["ochre"], label="Novel normal-GC leads"),
        mpatches.Patch(fc=PAL["plum"], label="Mis-framed canonical isoforms"),
        mpatches.Patch(fc=PAL["tard"], label="PRRC2A/B case study (+2)"),
        mpatches.Patch(fc=PAL["rescode"], label="Peer-reviewed benchmarks"),
        mpatches.Patch(fc=PAL["gamma0"], label="Rejected controls / cis-RNA"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5.8, loc="upper right", ncol=2, labelcolor=PAL["ink"])
