"""Figure 2, Panel C: Alignment audit distinguishing genuine shifts from biological/GC confounders."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    aud = json.loads((RES_DIR / "gate3c_prok_phage_audit.json").read_text())["prok_code_audits"]
    by_id = {r["id"]: r for r in aud}

    specs = [
        ("Mycoplasma (TGA->W)", "GCA_000011445.1", PAL["rescode"]),
        ("CBDATW01 (TGA->W, RF2-)", "GCA_965214965.1", PAL["ochre"]),
        ("Abscondita. (TGA->G)", "GCA_000503875.1", PAL["rescode"]),
        ("JAJRXV01 (TAG->E)", "GCA_024275075.1", PAL["ochre"]),
        ("TANB77 (+1:CGG)", "GCA_963931085.1", PAL["c5"]),
        ("UBA8317 (+1:TGA, RF2*)", "GCA_038131935.1", PAL["ochre"]),
        ("CAVSKA01 (+1:TGA)", "GCA_963728315.1", PAL["ochre"]),
        ("AGG:R->K (high-GC art.)", "GCA_026989495.1", PAL["gamma0"]),
        ("TGA->C (Sec cluster)", "GCA_040754215.1", PAL["gamma0"]),
    ]

    # Plot gene count vs RESCODE v2 vs Codetta delta (or distinct supporting genes + annotation tags)
    rows = []
    for disp, gid, col in reversed(specs):
        r = by_id[gid]
        ng = int(r["events"].get("n_distinct_genes", 0))
        v2b = float(r["v2_bits"])
        codb = float(r["codetta_bits"])
        rows.append((disp, ng, v2b, codb, col))

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[4] for r in rows]

    ax.barh(y, vals, color=cols, height=0.66)
    for yi, (disp, ng, v2b, codb, col) in enumerate(rows):
        tag = f"{ng}g ({v2b:.0f}b; Cod={codb:.0f}b)"
        ax.text(ng * 1.16, yi, tag, va="center", fontsize=5.1, color=PAL["ink"])

    ax.set_xscale("log")
    ax.set_xlim(4, 14000)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5.3, color=PAL["ink"])
    ax.set_xlabel("Distinct Swiss-Prot genes supporting call (log scale)", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=5.8, colors=PAL["ink"])
