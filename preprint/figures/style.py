"""Shared Nature journal styling and Okabe-Ito + Deep Red palette for RESCODE preprint.

Pure white backgrounds, crisp pure black typography (Helvetica + Menlo monospace + Computer Modern math),
zero gray background cards, zero gray text, and Okabe-Ito + Deep Red semantic palette.
"""
from pathlib import Path
from fignimble import Labels, Style

FIG_DIR = Path(__file__).resolve().parent
RES_DIR = FIG_DIR.parent.parent / "results"

PAL = {
    "rescode": "#0072B2",     # Okabe-Ito Blue: RESCODE / Lambda*
    "rescode_lt": "#FFFFFF",
    "cis": "#A50F15",         # Deep Red primary accent: Gamma_cis / Tardisphaera / primary highlight
    "cis_lt": "#FFFFFF",
    "tard": "#A50F15",        # Deep Red primary accent
    "tard_lt": "#FFFFFF",
    "c5": "#009E73",          # Okabe-Ito Bluish Green: C5-MTase +1 / Phage P1 dmt / LC-MS
    "c5_lt": "#FFFFFF",
    "ochre": "#E69F00",       # Okabe-Ito Orange: Pass-2 uoORF / novel leads / frameshifts
    "ochre_lt": "#FFFFFF",
    "plum": "#CC79A7",        # Okabe-Ito Reddish Purple: Phages / PRRC2B / comparisons
    "plum_lt": "#FFFFFF",
    "prrc2": "#0072B2",       # Okabe-Ito Blue
    "prrc2_lt": "#FFFFFF",
    "gamma0": "#AEB8C0",      # Neutral gray strictly for non-text bars, controls, and structures
    "gamma0_lt": "#FFFFFF",
    "rule": "#AEB8C0",        # Structural reference lines
    "grid": "#D6DDE3",        # Subtle axis hairline grid
    "bg_box": "#FFFFFF",      # Pure white box fill
    "ink": "#000000",         # Pure black ink for all text and borders
    "muted": "#000000",       # Failsafe: never emit gray text
}

STYLE = Style.journal(
    "nature",
    font="Helvetica",
    size=7.0,
    linewidth=0.65,
    labels=Labels.journal("nature", case="upper"),
    palette=[
        PAL["rescode"],
        PAL["tard"],
        PAL["c5"],
        PAL["ochre"],
        PAL["plum"],
        PAL["gamma0"],
    ],
    despine=True,
    rc={
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial"],
        "font.monospace": ["Menlo", "DejaVu Sans Mono"],
        "mathtext.fontset": "cm",
        "text.hinting": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.edgecolor": "#000000",
    },
)
