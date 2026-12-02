"""Figure 2, Panel A: Unified 64-codon MDL landscape across 291 GTDB R232 prokaryotes."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())
    prok = d["prok_phage_code_audit"]["prokaryotes"]
    rows = prok["top_50"][:18]

    labels = []
    vals = []
    cols = []
    for r in reversed(rows):
        acc = r["id"]
        role = r["role"]
        cls = r["top_class"]
        if "Mycoplasma" in role:
            lbl = f"Mycoplasma ({acc})"
            c = PAL["rescode"]
        elif "Absconditabacteria" in role:
            lbl = f"Absconditabact. ({acc})"
            c = PAL["rescode"]
        elif "Nriv7" in role:
            lbl = f"Nriv7 Spiroplasma ({acc})"
            c = PAL["rescode"]
        elif "tardisphaera" in role:
            lbl = f"Tardisphaeraceae ({acc})"
            c = PAL["tard"]
        elif cls == "frameshift":
            lbl = f"TANB77-clade ({acc})"
            c = PAL["rescode"]
        else:
            lbl = f"{acc} ({r['top_label']})"
            c = PAL["gamma0"]
        labels.append(lbl)
        vals.append(r["top_mdl_bits"])
        cols.append(c)

    y = np.arange(len(labels))
    ax.barh(y, vals, color=cols, height=0.72, edgecolor="none")
    for yi, v, r in zip(y, vals, reversed(rows)):
        tag = r["top_label"].split("(")[0].replace("->", r"$\rightarrow$")
        ax.text(v + 15, yi, f"{v:.0f}b [{tag}]", va="center", fontsize=5.3, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.2, color=PAL["ink"])
    ax.set_xlim(0, 1450)
    ax.set_xlabel(r"Symbol-table perturbation MDL $\Delta L_{\mathrm{code}}$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
    ax.axvline(102.7, ls=":", color=PAL["rule"], lw=0.75)
    ax.annotate(
        "Background max (102.7b)",
        xy=(103, 0.55), xytext=(480, 1.8),
        fontsize=5.6, color=PAL["ink"],
        arrowprops=dict(arrowstyle="->", color=PAL["ink"], lw=0.7),
    )
