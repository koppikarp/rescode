"""Figure 2, Panel D: 4,279 INPHARED phages + elimination of host-chromosome & indel-draft false positives."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g3 = json.loads((RES_DIR / "gate3_code_sweep.json").read_text())["phage_hits_ge12b"]
    g2_hn = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2a"]["phages"]["hard_neg"]

    items = []
    for r in g3:
        sh = r["v2_label"].split("(")[0].replace("->", r"$\rightarrow$")
        items.append((f"{r['id']} ({sh})", float(r["v2_bits"]), None, PAL["plum"]))
    for r in g2_hn:
        note = "indel draft" if r["id"] == "MH745368" else "host chr."
        items.append((f"{r['id']} ({note})", float(r["v2_bits"]), float(r["v1_bits"]), PAL["gamma0"]))

    rows = list(reversed(items))
    y = np.arange(len(rows))
    v2_vals = [r[1] for r in rows]
    cols = [r[3] for r in rows]

    ax.barh(y, v2_vals, color=cols, height=0.66)
    for yi, (lbl, v2v, v1v, col) in enumerate(rows):
        if v1v is not None:
            ax.scatter([v1v], [yi], facecolors="none", edgecolors=PAL["cis"], s=24, linewidths=1.0, zorder=5,
                       label="v1 false positive" if yi == 0 else None)
            ax.text(v1v + 4, yi, f"v2: 0.0b (v1: {v1v:.1f}b)", va="center", fontsize=5.2, color=PAL["ink"])
        else:
            ax.text(v2v + 4, yi, f"{v2v:.1f}b", va="center", fontsize=5.4, fontweight="bold", color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5.4, color=PAL["ink"])
    ax.set_xlim(0, 325)
    ax.set_xlabel(r"$\Gamma_{\mathrm{code}}$ MDL bit savings across 4,279 phages", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
    ax.axvline(15, ls="--", color=PAL["rule"], lw=0.65)
    ax.legend(frameon=False, fontsize=5.3, loc="lower right", labelcolor=PAL["ink"])
