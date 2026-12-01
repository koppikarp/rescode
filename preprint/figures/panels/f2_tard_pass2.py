"""Figure 2, Panel C: Closed-loop Pass-2 aRF1 R123 clamp & 4-stop ORF restoration."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["prok_phage_code_audit"]
    p2 = d["tardisphaera_pass2"]
    hit = p2["pass2_locked_cga_hits"][0]
    b_orf = p2["mp3918_orf_base"]
    f_orf = p2["mp3918_orf_4stop"]
    reann = p2["mp3918_reannotation"]

    metrics = [
        ("aRF1 R123\nlocked CGA", 100.0 * hit["n_locked"] / hit["n_clade"],
         f"{hit['n_locked']}/{hit['n_clade']}\n({hit['lambda_rec2_bits']:.1f}b)", PAL["tard"]),
        ("Other Arg\ndrifted", 100.0 * hit["other_anc_drift_frac"],
         f"{hit['other_anc_aa_drifted']}/{hit['other_anc_aa_cols']}\n(" + r"$d_{\mathrm{4D}}$" + f"={hit['max_d4d_jc']:.2f})", PAL["gamma0"]),
        ("Shadow ORFs\npruned", 100.0 * (b_orf["n_orfs"] - f_orf["n_orfs"]) / b_orf["n_orfs"],
         f"{b_orf['n_orfs']}" + r"$\rightarrow$" + f"{f_orf['n_orfs']}\n(med {int(b_orf['median_aa'])}" + r"$\rightarrow$" + f"{int(f_orf['median_aa'])}aa)", PAL["rescode"]),
        ("CGA ORFs\nwith LC-MS", 100.0 * reann["n_lcms_cterm_targets"] / reann["n_extra_stop_orfs"],
         f"{reann['n_lcms_cterm_targets']}/{reann['n_extra_stop_orfs']}\ntargets", PAL["c5"]),
    ]

    x = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    cols = [m[3] for m in metrics]
    ax.bar(x, vals, width=0.58, color=cols)
    for xi, (lbl, v, txt, col) in enumerate(metrics):
        ax.text(xi, v + 3, txt, ha="center", va="bottom", fontsize=5.4, color=PAL["ink"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=5.4, color=PAL["ink"])
    ax.set_ylim(0, 128)
    ax.set_ylabel("Percentage (%)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
