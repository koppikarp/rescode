"""Figure 1, Panel B: Exact O(L) dinucleotide Transfer-Matrix vs Monte Carlo runtime."""
import json
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    d = json.loads((RES_DIR / "v2_synthetic_calibration.json").read_text())
    rows = d["tm_vs_mc"]["speed_and_precision"]

    lens = [r["len_aa"] for r in rows]
    tm_ms = [r["tm_ms"] for r in rows]
    mc1k = [r["mc"]["1000"]["mc_ms"] for r in rows]
    mc10k = [r["mc"]["10000"]["mc_ms"] for r in rows]
    mc100k = [r["mc"]["100000"]["mc_ms"] for r in rows]

    ax.plot(lens, mc100k, "o-", color=PAL["cis"], lw=1.1, ms=3.4, label=r"MC $R = 10^5$")
    ax.plot(lens, mc10k, "s--", color=PAL["ochre"], lw=1.0, ms=3.0, label=r"MC $R = 10^4$")
    ax.plot(lens, mc1k, "^:", color=PAL["gamma0"], lw=1.0, ms=3.0, label=r"MC $R = 10^3$")
    ax.plot(lens, tm_ms, "D-", color=PAL["rescode"], lw=1.3, ms=3.6, label="Exact Dinuc TM (C++17)")

    ax.set_yscale("log")
    ax.set_xticks(lens)
    ax.set_ylim(0.03, 12000)
    ax.set_xlim(32, 128)
    ax.set_xlabel("Overlap length (codons)", fontsize=7.0, color=PAL["ink"])
    ax.set_ylabel("Runtime per interval (ms)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(labelsize=6.2, colors=PAL["ink"])

    sp120 = rows[-1]["mc"]["100000"]["speedup_vs_tm"]
    p100 = rows[-2]["tm_p0"]
    exp100 = int(f"{p100:.1e}".split("e")[1])
    mant100 = p100 / (10.0 ** exp100)
    ax.annotate(
        f"{sp120:,.0f}" + r"$\times$" + " faster vs $10^5$\n(exact " + rf"$p_0 = {mant100:.1f}\times 10^{{{exp100}}}$)",
        xy=(120, tm_ms[-1]), xytext=(48, 0.24),
        fontsize=5.6, fontweight="bold", color=PAL["ink"],
        bbox=dict(facecolor=PAL["bg_box"], edgecolor="none", alpha=0.92, pad=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["rescode"], lw=0.75),
    )
    ax.legend(
        frameon=False, fontsize=5.1, loc="upper center",
        ncol=2, columnspacing=0.8, handletextpad=0.4, labelcolor=PAL["ink"]
    )
