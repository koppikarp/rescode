"""Figure 4, Panel B: Theorem 4 Exact 3-stratum gnomAD v4.1 CMH forest plot across controls and leads."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    gn = json.loads((RES_DIR / "gate3c_gnomad_cohort.json").read_text())
    by_g = {r["gene"]: r for r in gn["per_locus"]}
    pooled = gn["pooled"]

    n_ctrl = sum(1 for r in gn["per_locus"] if r["class"] != "clean_novel_human_lead")
    n_nov = sum(1 for r in gn["per_locus"] if r["class"] == "clean_novel_human_lead")

    rows = [
        (f"Controls pooled (n={n_ctrl})", pooled["controls_ac1"], PAL["rescode"],
         f"{pooled['controls_ac1']['obs_stop']}/{pooled['controls_ac1']['poss_stop']}"),
        ("POLG (+2, Khan 2020)", by_g["POLG"]["ac1"], PAL["rescode"],
         f"{by_g['POLG']['ac1']['obs_test']}/{by_g['POLG']['ac1']['poss_test']}"),
        ("XBP1 (+1, Yoshida 2001)", by_g["XBP1"]["ac1"], PAL["rescode"],
         f"{by_g['XBP1']['ac1']['obs_test']}/{by_g['XBP1']['ac1']['poss_test']}"),
        ("PRRC2A (+2, prior)", by_g["PRRC2A"]["ac1"], PAL["tard"],
         f"{by_g['PRRC2A']['ac1']['obs_test']}/{by_g['PRRC2A']['ac1']['poss_test']}"),
        ("PRRC2B (+2, prior)", by_g["PRRC2B"]["ac1"], PAL["tard"],
         f"{by_g['PRRC2B']['ac1']['obs_test']}/{by_g['PRRC2B']['ac1']['poss_test']}"),
        ("HEXD (+2, small n)", by_g["HEXD"]["ac1"], PAL["rescode"],
         f"{by_g['HEXD']['ac1']['obs_test']}/{by_g['HEXD']['ac1']['poss_test']}"),
        ("FRMPD3 (+1, expl.)", by_g["FRMPD3"]["ac1"], PAL["ochre"],
         f"{by_g['FRMPD3']['ac1']['obs_test']}/{by_g['FRMPD3']['ac1']['poss_test']}"),
        ("C1orf167 (+1, expl.)", by_g["C1orf167"]["ac1"], PAL["ochre"],
         f"{by_g['C1orf167']['ac1']['obs_test']}/{by_g['C1orf167']['ac1']['poss_test']}"),
        ("ASXL1 (+1, pub. ctrl)", by_g["ASXL1"]["ac1"], PAL["rescode"],
         f"{by_g['ASXL1']['ac1']['obs_test']}/{by_g['ASXL1']['ac1']['poss_test']}"),
        ("HTR3D (+2, expl.)", by_g["HTR3D"]["ac1"], PAL["ochre"],
         f"{by_g['HTR3D']['ac1']['obs_test']}/{by_g['HTR3D']['ac1']['poss_test']}"),
        (f"Novel pooled (n={n_nov})", pooled["novel_cohort_ac1"], PAL["gamma0"],
         f"{pooled['novel_cohort_ac1']['obs_stop']}/{pooled['novel_cohort_ac1']['poss_stop']}"),
    ]

    y = np.arange(len(rows))
    for yi, (lbl, rec, col, frac) in enumerate(rows):
        raw_or = rec["exact_mle_or"] if rec["exact_mle_or"] is not None else 1.0
        or_val = max(raw_or, 0.008)
        lo = max(rec["exact_ci_lo"], 0.004)
        hi = min(rec["exact_ci_hi"], 5.0)
        ax.errorbar(
            or_val, yi,
            xerr=[[max(0.0, or_val - lo)], [max(0.0, hi - or_val)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.1, capsize=2.6, ms=4.0, zorder=4
        )
        txt = f"{frac}  OR={raw_or:.2f}, P={rec['p_exact_one_sided_less']:.2g}"
        ax.text(6.0, yi, txt, va="center", fontsize=4.9, color=PAL["ink"])

    ax.axvline(1.0, ls="--", color=PAL["rule"], lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 250.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5.1, color=PAL["ink"])
    ax.invert_yaxis()
    ax.set_xlabel("Exact CMH odds ratio (95% CI, AC>=1)", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=5.8, colors=PAL["ink"])
