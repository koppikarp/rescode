"""Figure 1, Panel D: Empirical detection power horizon across length x divergence."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["synthetic_calibration"]
    grid = d["power_horizon"]

    lengths = sorted({r["len_aa"] for r in grid})
    divs = sorted({r["d_4d"] for r in grid})
    mat = np.zeros((len(lengths), len(divs)), dtype=float)
    lookup = {(r["len_aa"], r["d_4d"]): r["power_15bits"] for r in grid}
    for i, L in enumerate(lengths):
        for j, dv in enumerate(divs):
            mat[i, j] = lookup[(L, dv)]

    ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto", origin="lower")
    ax.set_xticks(range(len(divs)))
    ax.set_xticklabels([f"{dv:.2g}" for dv in divs], fontsize=6.0, color=PAL["ink"])
    ax.set_yticks(range(len(lengths)))
    ax.set_yticklabels([str(L) for L in lengths], fontsize=6.0, color=PAL["ink"])
    ax.set_xlabel(r"Silent divergence $d_{\mathrm{4D}}$", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel("Overlap length (aa)", fontsize=7.0, color=PAL["ink"])

    for i in range(len(lengths)):
        for j in range(len(divs)):
            val = mat[i, j]
            col = "white" if val >= 0.58 else PAL["ink"]
            ax.text(j, i, f"{int(round(100*val))}", ha="center", va="center",
                    fontsize=5.6, color=col, fontweight="bold" if val >= 0.7 else "normal")
    ax.set_title(r"Power (%) at $\Lambda^* \geq 15$ bits", fontsize=6.8, color=PAL["ink"], pad=3)
