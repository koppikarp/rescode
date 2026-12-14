"""Figure 3, Panel A: Pan-prokaryotic and phage dual-coding discovery vs crushed v1 GC traps."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g3d = json.loads((RES_DIR / "gate3_dual_sweep.json").read_text())["prok_phage"]
    g2b = json.loads((RES_DIR / "gate2_benchmarks.json").read_text())["gate2b"]["phage_prok_targets"]
    g2_map = {r["family"]: float(r["v2_lambda_star"]) for r in g2b}

    # Build curated panel combining C5-MTases, peer-reviewed phages, novel sense candidates, and rejected GC traps
    c5 = g3d["c5mt_arch1_best"]
    items = [
        ("C5-MTase Arch1 (+1)", float(c5["lambda_star"]), PAL["c5"], f"{c5['len_aa']}aa"),
        ("C5-MTase Ctrls (all 5)", g2_map.get("C5MT_Controls", 0.0), PAL["gamma0"], "0/26 hits"),
    ]

    ph_map = {}
    for h in g3d["phage_hits_ge10b"]:
        sid = h.get("sseqid", "")
        key = sid.split("|")[-1] if "|" in sid else sid
        ph_map[key] = h

    for key, disp in (
        ("VG58_BPML5", "Phage gp58 (BPML5)"),
        ("PSBD_BPSYS", "Cyanophage psbD"),
        ("SPAN1_BPT7", "T7 Rz/Rz1 (peer-rev.)"),
        ("SPAN1_BPT3", "T3 Rz/Rz1 (peer-rev.)"),
        ("PORTL_BPHK7", "HK97 portal"),
    ):
        if key in ph_map:
            h = ph_map[key]
            items.append((f"{disp} ({h['frame']})", float(h["lambda_star"]), PAL["plum"], f"{h['len_aa']}aa"))

    pk_map = {h["family"]: h for h in g3d["prok_hits_ge10b"]}
    for key, disp in (
        ("ZRAR", "Prok ZRAR (+2)"),
        ("HYFB", "Prok HYFB (+1)"),
        ("SCPB", "Prok SCPB (+1)"),
        ("LYSN", "Prok LYSN (+2)"),
        ("ODB2", "Prok ODB2 (+1)"),
    ):
        if key in pk_map:
            h = pk_map[key]
            items.append((disp, float(h["lambda_star"]), PAL["rescode"], f"{h['len_aa']}aa"))

    # Add v1 high-GC false positives that collapsed in v2
    for key, disp in (("VG28", "VG28 (v1: 73.4b)"), ("VG20", "VG20 (v1: 59.0b)"), ("COBT", "COBT (v1: 67.7b)")):
        items.append((disp, g2_map.get(key, 0.0), PAL["gamma0"], "v2 rejected"))

    items.sort(key=lambda x: x[1])
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]

    ax.barh(y, vals, color=cols, height=0.68)
    for yi, (lbl, v, col, tag) in enumerate(items):
        ax.text(max(v, 0.0) + 3.0, yi, f"{v:.1f}b ({tag})", va="center", fontsize=5.1, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=5.2, color=PAL["ink"])
    ax.set_xlim(-14, 225)
    ax.axvline(0, color=PAL["ink"], lw=0.6)
    ax.axvline(15, ls="--", color=PAL["rule"], lw=0.7)
    ax.set_xlabel(r"Adversarial composite margin $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
