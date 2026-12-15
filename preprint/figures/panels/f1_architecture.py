"""Figure 1, Panel A: RESCODE v2 two-layer generative auditing suite architecture."""
import matplotlib.patches as mpatches
from style import PAL


def _box(ax, x, y, w, h, title, sub, accent_col):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
        fc=PAL["bg_box"], ec=PAL["ink"], lw=0.75, zorder=2
    )
    ax.add_patch(rect)
    bar = mpatches.Rectangle((x + 1.2, y + h - 1.6), w - 2.4, 1.1, fc=accent_col, ec="none", zorder=3)
    ax.add_patch(bar)
    ax.text(x + w / 2, y + h * 0.66, title, fontsize=6.5, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=4)
    ax.text(x + w / 2, y + h * 0.28, sub, fontsize=5.35,
            color=PAL["ink"], ha="center", va="center", zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", ly=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5,
                        color=PAL["ink"], lw=0.80),
        zorder=5,
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, label, fontsize=5.6,
                color=PAL["ink"], ha="center", va="center")


def draw(fig):
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 171.8)
    ax.set_ylim(0, 40)
    ax.axis("off")

    _box(ax, 0.8, 8.5, 31.5, 24, "Inputs",
         "6-frame DIAMOND BTOP\nMulti-species CDS MSAs\ngnomAD v4.1 variants", PAL["gamma0"])

    _arrow(ax, 32.3, 25.0, 39.2, 29.8)
    _arrow(ax, 32.3, 15.5, 39.2, 10.5)

    _box(ax, 39.2, 21.8, 45.0, 16.4,
         r"Layer 1: $\Gamma_{\mathrm{code}}$ (64-Codon)",
         "Conditional LG + Disjoint Events A/B/C\n" + r"$\geq$4-nt homopolymer-masked Binomial FS",
         PAL["tard"])

    _box(ax, 39.2, 1.6, 45.0, 17.0,
         r"Layer 2: $\Gamma_{\mathrm{dual}}$ (Composite Null)",
         r"Thm 1 Dinuc-GC3 MRF + Thm 2 Shadow" + "\n" + r"$\times$ Thm 3 Rerooted 61-State LG-CTMC",
         PAL["rescode"])

    _arrow(ax, 84.2, 30.0, 91.2, 24.5)
    _arrow(ax, 84.2, 10.2, 91.2, 16.5)

    _box(ax, 91.2, 7.0, 42.5, 27.0,
         "Calibration & Inference",
         "3-codon block-variance scaling\n"
         "Exon-reversed empirical decoy FDR\n"
         "Thm 4 exact 3-stratum CMH",
         PAL["c5"])

    _arrow(ax, 133.7, 20.5, 139.5, 20.5, r"$\Gamma_1$", ly=2.8)

    _box(ax, 139.5, 7.0, 31.5, 27.0,
         "Audited Outputs",
         "Triage & RF2/aRF1 locks\n"
         "1-exon antisense filter\n"
         "4-stop GFF3 & LC-MS/MS",
         PAL["ochre"])
