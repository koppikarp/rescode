"""Figure 4, Panel B: Exact 3-stratum gnomAD v4.1 CMH purifying selection on PRRC2A/B vs PRRC2C."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["human_100way_audit"]
    pg = d["prrc2_popgen_and_pass2"]
    by_g = pg["gnomad_by_gene"]
    pooled = pg["gnomad_pooled_prrc2a_b_f0_syn"]

    rows = [
        ("PRRC2A+B\npooled", pooled, PAL["rescode"]),
        ("PRRC2A\nF0=syn", by_g["PRRC2A"]["f0_syn_stop_vs_nonstop"], PAL["tard"]),
        ("PRRC2B\nF0=syn", by_g["PRRC2B"]["f0_syn_stop_vs_nonstop"], PAL["ochre"]),
        ("PRRC2C\nneg. ctrl", by_g["PRRC2C"]["f0_syn_stop_vs_nonstop"], PAL["gamma0"]),
    ]

    y = np.arange(len(rows))
    for yi, (lbl, rec, col) in enumerate(rows):
        or_val = max(rec["exact_mle_or"], 0.002)
        lo = max(rec["exact_ci_lo"], 0.001)
        hi = min(rec["exact_ci_hi"], 4.0)
        ax.errorbar(
            or_val, yi,
            xerr=[[max(0.0, or_val - lo)], [max(0.0, hi - or_val)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.2, capsize=3.0, ms=4.8, zorder=4
        )
        txt = f"OR={rec['exact_mle_or']:.3f}, P={rec['p_exact_one_sided_less']:.1e} ({rec['mdl_pop_bits']:.1f}b)"
        ax.text(min(hi * 1.15, 1.8), yi + 0.20, txt, va="center", fontsize=5.5, color=PAL["ink"])

    ax.axvline(1.0, ls="--", color=PAL["rule"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.0008, 12.0)
    ax.set_ylim(-0.6, 3.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.0, color=PAL["ink"])
    ax.invert_yaxis()
    ax.set_xlabel("Exact conditional MLE odds ratio (95% CI)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
