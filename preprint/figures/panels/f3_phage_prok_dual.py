"""Figure 3, Panel A: Prokaryotic & phage dual-coding scan vs rejected negative-delta4D & GC traps."""
import json
import numpy as np
from style import PAL, RES_DIR


def draw(fig):
    ax = fig.add_subplot(111)
    g3d = json.loads((RES_DIR / "gate3_dual_sweep.json").read_text())["prok_phage"]
    g2b = json.loads((RES_DIR / "gate2_v21_benchmarks.json").read_text())["gate2b"]["targets"]
    g2_map = {r["name"]: float(r["v21_lambda_star"]) for r in g2b}

    items = [
        ("C5-MTase Ctrls (0/26)", g2_map.get("C5MT_Controls", 0.0), PAL["gamma0"], "rejected"),
        ("Arch-1 C5-MTase (+1)", g2_map.get("C5MT_Arch1", 0.0), PAL["c5"], "153aa"),
    ]

    ph_map = {}
    for h in g3d["phage_hits_ge10b"]:
        sid = h.get("sseqid", "")
        key = sid.split("|")[-1] if "|" in sid else sid
        ph_map[key] = h

    for key, disp in (
        ("VG58_BPML5", "Phage gp58 (BPML5)"),
        ("SPAN1_BPT7", "T7 Rz/Rz1 (peer-rev.)"),
        ("PSBD_BPSYS", "Cyanophage psbD"),
        ("SPAN1_BPT3", "T3 Rz/Rz1 (peer-rev.)"),
    ):
        if key in ph_map:
            h = ph_map[key]
            items.append((f"{disp} ({h['frame']})", float(h["lambda_star"]), PAL["plum"], f"{h['len_aa']}aa"))

    pk_map = {h["family"]: h for h in g3d["prok_hits_ge10b"]}
    for key, disp in (
        ("ODB2", "Prok ODB2 (+1)"),
        ("MOEA", "Prok MOEA (+1)"),
        ("PEPD", "Prok PEPD (+1)*"),
        ("NIT1", "Prok NIT1 (+1)"),
    ):
        if key in pk_map:
            h = pk_map[key]
            items.append((disp, float(h["lambda_star"]), PAL["rescode"], f"{h['len_aa']}aa"))

    for key, disp in (
        ("ZRAR", "ZRAR (flank-masked neg.-4D)"),
        ("SCPB", "SCPB (flank-masked neg.-4D)"),
        ("VG28", "VG28 (high-GC neg.)"),
        ("COBT", "COBT (high-GC neg.)"),
    ):
        items.append((disp, g2_map.get(key, 0.0), PAL["gamma0"], "flank-masked"))

    items.sort(key=lambda x: x[1])
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]

    ax.barh(y, vals, color=cols, height=0.68)
    for yi, (lbl, v, col, tag) in enumerate(items):
        ax.text(max(v, 0.0) + 1.5, yi, f"{v:.1f}b ({tag})", va="center", fontsize=5.1, color=PAL["ink"])

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=5.2, color=PAL["ink"])
    ax.set_xlim(-12, 62)
    ax.axvline(0, color=PAL["ink"], lw=0.6)
    ax.axvline(15, ls="--", color=PAL["rule"], lw=0.7)
    ax.set_xlabel(r"Adversarial composite margin $\Lambda^*$ (bits)", fontsize=7.0, color=PAL["ink"])
    ax.tick_params(axis="x", labelsize=6.0, colors=PAL["ink"])
