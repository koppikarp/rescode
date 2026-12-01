"""Figure 3, Panel A: Dual-frame MDL discovery across C5-MTase +1, INPHARED phages, and prokaryotes."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["prok_phage_dual_audit"]
    c5 = d["c5mtase_cohort_audit"]
    c5_hit = c5["arch1_msa_rescode_hits"][0]
    c5_m0 = c5["arch1_msa_rescode_hits"][1]

    items = [
        ("C5-MTase Arch1 (+1)", c5_hit["lambda_star"], PAL["c5"],
         f"{c5_hit['len_aa']}aa, " + r"$\Delta_{\mathrm{4D}}$" + f"={c5_hit['delta_4d']:+.2f}"),
        ("C5-MTase shadow (-0)", max(c5_m0["lambda_star"], -5.0), PAL["gamma0"], "shadowed"),
    ]
    for h in d["phage_blind_scan"]["top_40"][:7]:
        if h["family"] in ("VGA", "SPAN1_348", "VG28", "VG63"):
            disp = "VGA/B" if h["family"] == "VGA" else h["family"]
            items.append((f"Phage {disp} ({h['frame']})", h["lambda_star"], PAL["plum"], f"{h['len_aa']}aa"))
    for h in d["prokaryote_blind_scan"]["top_40"][:5]:
        items.append((f"Prok {h['family']} ({h['frame']})", h["lambda_star"], PAL["rescode"], f"{h['len_aa']}aa"))

    items.sort(key=lambda x: x[1])
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]

    ax.barh(y, vals, color=cols, height=0.68)
    for yi, (lbl, v, col, tag) in enumerate(items):
        xpos = max(v, 0) + 3
        ax.text(xpos, yi, f"{v:.1f}b ({tag})", va="center", fontsize=5.5, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=5.8, color=PAL["ink"])
    ax.set_xlim(-18, 228)
    ax.axvline(0, color=PAL["ink"], lw=0.6)
    ax.axvline(15, ls="--", color=PAL["rule"], lw=0.7)
    ax.set_xlabel(r"Adversarial MDL margin $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
