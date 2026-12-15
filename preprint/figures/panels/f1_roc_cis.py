"""Figure 1, Panel C: Frame-aware Layer 2 benchmark (RESCODE v2.1 vs OLGenie.pl & Z_4D)."""
import json
import numpy as np
from style import PAL, RES_DIR


def _roc_curve(pos, neg):
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    thrs = np.sort(np.unique(np.concatenate([pos, neg])))[::-1]
    fpr = [0.0]
    tpr = [0.0]
    for t in thrs:
        tpr.append(float(np.mean(pos >= t)))
        fpr.append(float(np.mean(neg >= t)))
    fpr.append(1.0)
    tpr.append(1.0)
    return fpr, tpr


def draw(fig):
    ax = fig.add_subplot(111)
    g2 = json.loads((RES_DIR / "gate2_v21_benchmarks.json").read_text())["gate2b"]
    summ = g2["summary"]["aucs"]["published_conserved_vs_34_hard_neg"]
    rows = g2["targets"]
    pub_cons = [r for r in rows if r["group"] in ("pub_conserved_human", "pub_conserved_phage")]
    all_neg = [r for r in rows if r["group"].startswith("hard_neg_")]

    def _get(key):
        return [float(r[key]) for r in pub_cons], [float(r[key]) for r in all_neg]

    p_v2, n_v2 = _get("v21_lambda_star")
    p_ol, n_ol = _get("olgenie_z")
    p_z4, n_z4 = _get("z_4d")

    fv2, tv2 = _roc_curve(p_v2, n_v2)
    fol, tol = _roc_curve(p_ol, n_ol)
    fz4, tz4 = _roc_curve(p_z4, n_z4)

    ax.plot([0, 1], [0, 1], ":", color=PAL["rule"], lw=0.7)
    ax.plot(fol, tol, "--", color=PAL["cis"], lw=1.05,
            label=f"OLGenie.pl (AUC={summ['olgenie_real']['roc_auc']:.2f})")
    ax.plot(fz4, tz4, ":", color=PAL["ochre"], lw=1.25,
            label=r"$Z_{\mathrm{4D}}$" + f" (AUC={summ['z_4d']['roc_auc']:.2f})")
    ax.plot(fv2, tv2, "-", color=PAL["rescode"], lw=1.55,
            label=f"RESCODE v2.1 (AUC={summ['rescode_v21']['roc_auc']:.2f})")

    tpr12 = float(np.mean(np.asarray(p_v2) >= 12.0))
    fpr12 = float(np.mean(np.asarray(n_v2) >= 12.0))
    ax.scatter([fpr12], [tpr12], s=22, color=PAL["rescode"], zorder=5)
    ax.annotate(
        r"$\Lambda^*\geq 12$b: 0/28 cis/CpG/GC" + "\n0/100 random decoys",
        xy=(fpr12, tpr12), xytext=(0.14, 0.72),
        fontsize=5.2, fontweight="bold", color=PAL["ink"],
        bbox=dict(facecolor=PAL["bg_box"], edgecolor="none", alpha=0.92, pad=0.6),
        arrowprops=dict(arrowstyle="->", color=PAL["rescode"], lw=0.7),
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False positive rate (34 hard negs)", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel("True positive rate (6 pub. pos.)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.2, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.2, loc="lower right", labelcolor=PAL["ink"])
