"""Figure 2, Panel D: Blind genetic-code discovery across 5,063 INPHARED bacteriophages."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["prok_phage_code_audit"]
    phages = d["inphared_phages"]["top_40_recoded_phages"]

    y = np.arange(len(phages))
    vals = [r["top_mdl_bits"] for r in reversed(phages)]
    def _lbl(r):
        rid = r["id"]
        sh = r["top_label"].split("(")[0].replace("->", r"$\rightarrow$")
        if rid == "MH745368":
            return f"{rid} (518 fs draft)"
        if rid.startswith("CP"):
            return f"{rid} (host chr.)"
        return f"{rid} ({sh})"
    lbls = [_lbl(r) for r in reversed(phages)]
    cols = [
        PAL["gamma0"] if (r["id"] == "MH745368" or r["id"].startswith("CP"))
        else (PAL["plum"] if r["top_class"] == "stop_to_sense" else PAL["ochre"])
        for r in reversed(phages)
    ]

    ax.barh(y, vals, color=cols, height=0.68)
    for yi, v, r in zip(y, vals, reversed(phages)):
        x_txt = v + 2.5 if (v < 10 or v > 20) else 22.0
        ax.text(x_txt, yi, f"{v:.1f}b", va="center", fontsize=5.6, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=5.8, color=PAL["ink"])
    ax.set_xlim(0, 162)
    ax.set_xlabel("MDL bit savings across 5,063 phages", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
    ax.axvline(20, ls="--", color=PAL["rule"], lw=0.65)
