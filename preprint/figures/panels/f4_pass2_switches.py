"""Figure 4, Panel C: Pass-2 translational access & bystander-free CBE knockout switches."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["human_100way_audit"]
    pg = d["prrc2_popgen_and_pass2"]
    p2a = pg["pass2_and_switches"]["PRRC2A"]
    p2b = pg["pass2_and_switches"]["PRRC2B"]
    nsw = d["top_novel_switches"]

    sw_list = [
        ("PRRC2A", p2a["top_10_switches"][0], PAL["tard"]),
        ("PRRC2B", p2b["top_10_switches"][0], PAL["plum"]),
        ("ZNF781", nsw["ZNF781"][0], PAL["ochre"]),
        ("GLUD1", nsw["GLUD1"][0], PAL["c5"]),
        ("ENSG..286098", nsw["ENSG00000286098"][0], PAL["rescode"]),
        ("SVEP1", nsw["SVEP1"][0], PAL["gamma0"]),
    ]

    y = np.arange(len(sw_list))
    ratios = [s["codon_usage_ratio"] for _, s, _ in reversed(sw_list)]
    cols = [c for _, _, c in reversed(sw_list)]
    lbls = [
        f"{g} {s['change']} ({s['alt_aa_change'].split()[0]})"
        for g, s, _ in reversed(sw_list)
    ]

    ax.barh(y, ratios, color=cols, height=0.62)
    for yi, (r, (g, s, _)) in enumerate(zip(ratios, reversed(sw_list))):
        pam = s["best_pam"] or s["editor_class"]
        ax.text(r + 0.03, yi, f"{r:.2f}" + r"$\times$" + f" [{pam}]", va="center", fontsize=5.5, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=5.5, fontfamily="monospace", color=PAL["ink"])
    ax.set_xlim(0, 2.55)
    ax.axvline(1.0, ls=":", color=PAL["rule"], lw=0.7)
    ax.set_xlabel("Synonymous codon ratio (alt / ref)", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
    ax.set_title(
        r"NGG-PAM CBE switches (GTEx $\geq$ 98.9%, 183-nt uoORF)",
        fontsize=5.4, color=PAL["ink"], pad=3,
    )
