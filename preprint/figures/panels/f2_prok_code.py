"""Figure 2, Panel A: Prokaryotic Gamma_code scan across 708 GTDB genomes."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    aud = json.loads((RES_DIR / "gate3c_prok_phage_audit.json").read_text())["prok_code_audits"]
    g2_hn = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2a"]["prok"]["hard_neg"]
    by_id = {r["id"]: r for r in aud}
    hn_max = max(float(r["v2_bits"]) for r in g2_hn)

    # Curated representative slice across all verified leads, benchmarks, and rejected confounders
    picked_specs = [
        ("GCA_000011445.1", "Mycoplasma mycoides", "TGA->W", PAL["rescode"]),
        ("GCA_964031115.1", "Nriv7 Spiroplasma", "TGA->W", PAL["rescode"]),
        ("GCA_965214965.1", "o__CBDATW01 (novel, RF2-)", "TGA->W", PAL["ochre"]),
        ("GCA_000503875.1", "Absconditabacteria SR1", "TGA->G", PAL["rescode"]),
        ("GCA_963931085.1", "TANB77 (Xu, +1:CGG)", "+1:CGG", PAL["c5"]),
        ("GCA_963931445.1", "TANB77 sister", "+1:CGG", PAL["c5"]),
        ("GCA_049966815.1", "Tardisphaera (UBA168)", "CGA->*", PAL["tard"]),
        ("GCA_050886295.1", "Tardisphaera MP-3918", "CGA->*", PAL["tard"]),
        ("GCA_026989495.1", "AGG:R->K (high-GC art.)", "AGG:R->K", PAL["gamma0"]),
        ("GCA_038131935.1", "o__UBA8317 (cand. +1)", "+1:TGA", PAL["ochre"]),
        ("GCA_963728315.1", "f__CAVSKA01 (cand. +1)", "+1:TGA", PAL["ochre"]),
        ("GCA_040754215.1", "JACPPY01 (Sec cluster)", "TGA->C", PAL["gamma0"]),
        ("GCA_024275075.1", "c__JAJRXV01 (novel)", "TAG->E", PAL["ochre"]),
    ]

    rows = []
    for gid, disp, tag, col in picked_specs:
        v = float(by_id[gid]["v2_bits"])
        rows.append((disp, v, tag, col))
    rows.append(("GCA_029210625.1 (GC3=0.90)", max(hn_max, 0.5), "0.0b", PAL["gamma0"]))

    rows_rev = list(reversed(rows))
    y = np.arange(len(rows_rev))
    vals = [r[1] for r in rows_rev]
    cols = [r[3] for r in rows_rev]

    ax.barh(y, vals, color=cols, height=0.70, edgecolor="none")
    for yi, (disp, v, tag, col) in enumerate(rows_rev):
        show_v = 0.0 if disp.startswith("GCA_0292") else v
        lbl = f"0.0b" if show_v == 0.0 else f"{show_v:.1f}b [{tag.replace('->', r'->')}]"
        ax.text(v * 1.15 if show_v > 0 else 1.2, yi, lbl, va="center", fontsize=5.1, color=PAL["ink"])

    ax.set_xscale("log")
    ax.set_xlim(0.4, 24000)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_rev], fontsize=5.2, color=PAL["ink"])
    ax.set_xlabel(r"$\Gamma_{\mathrm{code}}$ MDL bit savings (log scale)", fontsize=6.8, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=5.8, colors=PAL["ink"])
    ax.axvline(15, ls="--", color=PAL["rule"], lw=0.7)
    ax.text(16.5, 0.25, "15b", fontsize=5.2, color=PAL["ink"])
