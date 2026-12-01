"""Figure 1, Panel A: Unified closed-loop RESCODE decoding-grammar auditing architecture."""
import matplotlib.patches as mpatches
from style import PAL


def _box(ax, x, y, w, h, title, sub, accent_col):
    # Clean white fill + crisp black border + thin semantic top accent bar (zero gray card fill)
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
        fc=PAL["bg_box"], ec=PAL["ink"], lw=0.75, zorder=2
    )
    ax.add_patch(rect)
    bar = mpatches.Rectangle((x + 1.2, y + h - 1.6), w - 2.4, 1.1, fc=accent_col, ec="none", zorder=3)
    ax.add_patch(bar)
    ax.text(x + w / 2, y + h * 0.63, title, fontsize=6.8, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=4)
    ax.text(x + w / 2, y + h * 0.28, sub, fontsize=5.8,
            color=PAL["ink"], ha="center", va="center", zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", ly=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=9,
                        color=PAL["ink"], lw=0.80),
        zorder=5,
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, label, fontsize=6.0,
                color=PAL["ink"], ha="center", va="center")


def draw(fig):
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 171.8)
    ax.set_ylim(0, 40)
    ax.axis("off")

    _box(ax, 1, 9, 32, 23, "Stage 1: Raw Data",
         "6-frame DIAMOND BTOP\n& Multi-species CDS MSAs", PAL["gamma0"])

    _arrow(ax, 33, 20.5, 40.5, 20.5)

    _box(ax, 40.5, 22.5, 41.5, 16, "Symbol-Table Channel",
         "64-codon LLR + ORF\n+ poly-T " + r"($\Gamma_{\mathrm{code}}$)", PAL["tard"])
    _box(ax, 40.5, 2, 41.5, 16.5, "Dual-Frame Channel",
         r"$O(L)$" + " TM stop-null + NSR-4D\n+ 3-phase tensor " + r"($\Gamma_{\mathrm{dual}}$)", PAL["rescode"])

    _arrow(ax, 82, 30.5, 89.5, 24)
    _arrow(ax, 82, 10.5, 89.5, 17)

    _box(ax, 89.5, 7.5, 39.5, 26, "Stage 3: MDL Arbitration",
         r"$\min(\Lambda_{\mathrm{vs}\,\Gamma_0},\,\Lambda_{\mathrm{vs}\,\Gamma_{\mathrm{cis}}})$" + "\n+ Shadowing + gnomAD CMH", PAL["c5"])

    _arrow(ax, 129, 20.5, 136.5, 20.5, r"$\Gamma_1$", ly=2.8)

    _box(ax, 136.5, 7.5, 34.3, 26, "Stage 4: Pass-2 & Assays",
         "Recoding clamp (aRF1 R123)\nKozak/uoORF access\nReannotation, LC-MS & CBE", PAL["ochre"])
