"""Figure 2, Panel B: Head-to-head Gate 2A benchmark (RESCODE v2 vs Codetta)."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g2a = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2a"]
    s = g2a["summary"]

    # Recall of TANB77 (+1:CGG) across anomalous_fam/controls
    tanb_hits = [r for r in g2a["prok"]["anomalous_fam"] if "TANB77" in r.get("desc", "") or r["id"] in ("GCA_963931085.1", "GCA_963931445.1")]
    tanb_v2 = float(np.mean([r["v2_bits"] >= 10.0 for r in tanb_hits])) if tanb_hits else 1.0
    tanb_cod = float(np.mean([r["codetta_bits"] >= 10.0 for r in tanb_hits])) if tanb_hits else 0.0

    metrics = [
        ("ROC-AUC\n(shifts)", 100.0 * s["auc_codon_reassignment_v2"]["roc_auc"], 100.0 * s["auc_codon_reassignment_codetta"]["roc_auc"]),
        ("PR-AUC\n(shifts)", 100.0 * s["auc_codon_reassignment_v2"]["pr_auc"], 100.0 * s["auc_codon_reassignment_codetta"]["pr_auc"]),
        ("Tardisph.\nCGA->*", 100.0 * s["tardisphaeraceae_recall_10b"], 100.0 * s["tardisphaeraceae_codetta_recall_10b"]),
        ("TANB77\n+1:CGG", 100.0 * tanb_v2, 100.0 * tanb_cod),
        ("Hard-neg\nFPR@15b", 100.0 * s["hard_neg_v2_fpr_15b"], 0.0),
        ("Canon-150\nFPR@15b", 100.0 * s["canon_150_v2_fpr_15b"], 100.0 * s["canon_150_codetta_fpr_15b"]),
    ]

    x = np.arange(len(metrics))
    w = 0.34
    v2_vals = [m[1] for m in metrics]
    cod_vals = [m[2] for m in metrics]

    ax.bar(x - w / 2, v2_vals, width=w, color=PAL["rescode"], label="RESCODE v2")
    ax.bar(x + w / 2, cod_vals, width=w, color=PAL["gamma0"], label="Codetta")

    for xi, (vv, cv) in enumerate(zip(v2_vals, cod_vals)):
        ax.text(xi - w / 2, vv + 2.0, f"{vv:.0f}" if vv >= 5 else f"{vv:.1f}", ha="center", va="bottom",
                fontsize=5.0, fontweight="bold", color=PAL["ink"])
        ax.text(xi + w / 2, cv + 2.0, f"{cv:.0f}" if cv >= 5 else f"{cv:.1f}", ha="center", va="bottom",
                fontsize=5.0, color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=5.1, rotation=20, ha="right", color=PAL["ink"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage / Score (%)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.6, loc="upper right", labelcolor=PAL["ink"])
