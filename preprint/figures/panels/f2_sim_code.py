"""Figure 2, Panel B: Synthetic Gamma_code calibration across GC3 extremes."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())
    rows = d["synthetic_calibration"]["gamma_code_calibration"]

    modes = ["canonical", "sense_to_stop", "stop_to_sense", "sense_to_sense", "frameshift_plus1"]
    mlbls = ["Canonical", r"Sense$\rightarrow\ast$", r"$\ast\rightarrow$Sense", r"Sense$\rightarrow$Sense", "+1 FS"]
    gcs = [0.25, 0.50, 0.75]
    gc_cols = [PAL["ochre"], PAL["rescode"], PAL["tard"]]

    x = np.arange(len(modes))
    w = 0.25
    lookup = {(r["true_mode"], r["gc3"]): r["top_mdl_bits"] for r in rows}

    for gi, gc in enumerate(gcs):
        vals = [max(lookup[(m, gc)], 1.0) for m in modes]
        ax.bar(x + (gi - 1) * w, vals, width=w, color=gc_cols[gi], label=f"GC3={int(gc*100)}%")

    ax.set_yscale("log")
    ax.set_ylim(0.5, 9000)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=5.8, rotation=18, ha="right", color=PAL["ink"])
    ax.set_ylabel("MDL bit savings (+1 offset)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.axhline(20, ls="--", color=PAL["rule"], lw=0.7)
    ax.legend(frameon=False, fontsize=5.4, loc="upper left", ncol=3, columnspacing=0.6, labelcolor=PAL["ink"])
