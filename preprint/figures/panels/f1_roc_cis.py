"""Figure 1, Panel C: Adversarial ROC separating Gamma_dual from Gamma_cis hairpins."""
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
    d = json.loads((RES_DIR / "master_rescode_results.json").read_text())["synthetic_calibration"]
    dists = d["sample_distributions"]
    summ = d["adversarial_cis_summary"]

    f_d4d, t_d4d = _roc_curve(dists["gamma_dual"]["delta_4d"], dists["gamma_cis"]["delta_4d"])
    f_l0, t_l0 = _roc_curve(dists["gamma_dual"]["lambda_vs_gamma0"], dists["gamma_cis"]["lambda_vs_gamma0"])
    f_ls, t_ls = _roc_curve(dists["gamma_dual"]["lambda_star"], dists["gamma_cis"]["lambda_star"])

    ax.plot([0, 1], [0, 1], ":", color=PAL["rule"], lw=0.7)
    ax.plot(f_d4d, t_d4d, "--", color=PAL["gamma0"], lw=1.0,
            label=r"Naive $\Delta_{\mathrm{4D}}$ " + f"(AUC={summ['naive_delta_4d']['auc_vs_gamma_cis']:.2f})")
    ax.plot(f_l0, t_l0, "-.", color=PAL["cis"], lw=1.0,
            label=r"$\Lambda_{\mathrm{vs}\,\Gamma_0}$ " + f"(AUC={summ['lambda_vs_gamma0']['auc_vs_gamma_cis']:.2f})")
    ax.plot(f_ls, t_ls, "-", color=PAL["rescode"], lw=1.4,
            label=r"RESCODE $\Lambda^*$ " + f"(AUC={summ['rescode_lambda_star']['auc_vs_gamma_cis']:.2f})")

    op15 = d["operating_points"]["15.0"]
    ax.scatter([op15["lambda_star_fpr_cis"]], [op15["lambda_star_tpr"]],
               s=22, color=PAL["rescode"], zorder=5)
    ax.text(op15["lambda_star_fpr_cis"] + 0.04, op15["lambda_star_tpr"] + 0.02,
            f"15b: FPR={100*op15['lambda_star_fpr_cis']:.1f}%",
            fontsize=5.8, color=PAL["ink"], fontweight="bold",
            bbox=dict(facecolor=PAL["bg_box"], edgecolor="none", alpha=0.9, pad=0.5))

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(r"False positive rate on $\Gamma_{\mathrm{cis}}$", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel(r"True positive rate on $\Gamma_{\mathrm{dual}}$", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.2, colors=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.6, loc="lower right", labelcolor=PAL["ink"])
