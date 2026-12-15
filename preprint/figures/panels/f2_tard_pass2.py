"""Figure 2, Panel C: Alignment audit distinguishing genuine shifts from biological/GC confounders."""
import json
import re
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    aud = json.loads((RES_DIR / "gate3c_prok_phage_audit.json").read_text())["prok_code_audits"]
    g2a = json.loads((RES_DIR / "gate2_v21_benchmarks.json").read_text())["gate2a"]
    cod_real = {}
    for lst in (g2a["balanced_positives_8"], g2a["special_and_taxonomic_audits"], g2a["negatives_35"]):
        for r in lst:
            if "codetta_max_bits" in r:
                cod_real[r["id"]] = float(r["codetta_max_bits"])
    by_id = {r["id"]: r for r in aud}

    specs = [
        ("Mycoplasma (TGA->W)", "GCA_000011445.1", PAL["rescode"]),
        ("CBDATW01 (Mycopl. MAG)", "GCA_965214965.1", PAL["ochre"]),
        ("Abscondita. (TGA->G)", "GCA_000503875.1", PAL["rescode"]),
        ("JAJRXV01 (TAG->E)", "GCA_024275075.1", PAL["ochre"]),
        ("TANB77 (+1:CGG)", "GCA_963931085.1", PAL["c5"]),
        ("UBA8317 (+1:TGA, RF2*)", "GCA_038131935.1", PAL["ochre"]),
        ("CAVSKA01 (+1:TGA)", "GCA_963728315.1", PAL["ochre"]),
        ("AGG:R->K (high-GC art.)", "GCA_026989495.1", PAL["gamma0"]),
        ("TGA->C (Sec cluster)", "GCA_040754215.1", PAL["gamma0"]),
    ]

    rows = []
    for disp, gid, col in reversed(specs):
        r = by_id[gid]
        m_ng = re.search(r"(\d+)g\)", str(r.get("v2_label", "")))
        ng = int(m_ng.group(1)) if m_ng else int(r["events"].get("n_distinct_genes", 0))
        v2b = float(r["v2_bits"])
        codb = cod_real.get(gid)
        abl = float(r["codetta_bits"])
        rows.append((disp, ng, v2b, codb, abl, col))

    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    cols = [r[5] for r in rows]

    ax.barh(y, vals, color=cols, height=0.66)
    for yi, (disp, ng, v2b, codb, abl, col) in enumerate(rows):
        tag = f"{ng}g ({v2b:.0f}b; Cod={codb:.0f}b)" if codb is not None else f"{ng}g ({v2b:.0f}b; Abl={abl:.0f}b)"
        ax.text(ng * 1.16, yi, tag, va="center", fontsize=5.1, color=PAL["ink"])

    ax.set_xscale("log")
    ax.set_xlim(4, 14000)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5.3, color=PAL["ink"])
    ax.set_xlabel("Distinct Swiss-Prot genes supporting call (log scale)", fontsize=6.6, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=5.8, colors=PAL["ink"])
