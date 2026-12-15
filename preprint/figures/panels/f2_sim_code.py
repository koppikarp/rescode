"""Figure 2, Panel B: Non-pseudoreplicated Gate 2A benchmark (RESCODE v2.1 vs real Codetta)."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g2a = json.loads((RES_DIR / "gate2_v21_benchmarks.json").read_text())["gate2a"]
    a8 = g2a["auc_8_clades"]
    a7 = g2a["auc_7_codetta_domain"]
    bn = g2a["binary_metrics"]
    sp_map = {r["id"]: r for r in g2a["special_and_taxonomic_audits"]}

    tanb_ids = ("GCA_963931085.1", "GCA_963931445.1")
    tanb_v2 = float(np.mean([sp_map[i]["v2_bits"] >= 12.0 for i in tanb_ids]))
    tanb_cod = float(np.mean([sp_map[i].get("codetta_binary", False) for i in tanb_ids]))

    metrics = [
        ("ROC-AUC\n(8 clades)", 100.0 * a8["rescode_v21"]["roc_auc"], 100.0 * a8["codetta_real_max_bits"]["roc_auc"]),
        ("PR-AUC\n(8 clades)", 100.0 * a8["rescode_v21"]["pr_auc"], 100.0 * a8["codetta_real_max_bits"]["pr_auc"]),
        ("ROC-AUC\n(7 Codetta)", 100.0 * a7["rescode_v21"]["roc_auc"], 100.0 * a7["codetta_real_max_bits"]["roc_auc"]),
        ("Tardisph.\n13/13 CGA*", 100.0 * bn["tardisphaeraceae_13_rescode_recall_12b"], 0.0),
        ("TANB77\n+1:CGG", 100.0 * tanb_v2, 100.0 * tanb_cod),
        ("Neg-35\nFPR", 100.0 * (1.0 - bn["rescode_ge12b_spec_35"]), 100.0 * (1.0 - bn["codetta_prob0.9999_spec_35"])),
    ]

    x = np.arange(len(metrics))
    w = 0.34
    v2_vals = [m[1] for m in metrics]
    cod_vals = [m[2] for m in metrics]

    ax.bar(x - w / 2, v2_vals, width=w, color=PAL["rescode"], label="RESCODE")
    ax.bar(x + w / 2, cod_vals, width=w, color=PAL["gamma0"], label="Codetta (Pfam)")

    for xi, (vv, cv) in enumerate(zip(v2_vals, cod_vals)):
        ax.text(xi - w / 2, vv + 2.0, f"{vv:.0f}" if vv >= 5 else f"{vv:.1f}", ha="center", va="bottom",
                fontsize=5.0, fontweight="bold", color=PAL["ink"])
        ax.text(xi + w / 2, cv + 2.0, f"{cv:.0f}" if cv >= 5 else f"{cv:.1f}", ha="center", va="bottom",
                fontsize=5.0, color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=5.1, rotation=20, ha="right", color=PAL["ink"])
    ax.set_ylim(0, 134)
    ax.set_ylabel("Percentage / Score (%)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="y", labelsize=6.0, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.4, loc="upper right", ncol=2, columnspacing=0.8, labelcolor=PAL["ink"])
