"""Figure 2: Unified cross-domain genetic-code discovery, Pass-2 aRF1 R123 clamp, and INPHARED phages."""
from fignimble import Figure
from style import STYLE

fig = Figure(width=177.8, height=130, style=STYLE)
fig.panel("panels/f2_prok_code.py", x=3, y=2, w=105, h=62)
fig.panel("panels/f2_sim_code.py", x=112, y=2, w=62.8, h=62)
fig.panel("panels/f2_tard_pass2.py", x=3, y=68, w=85, h=59)
fig.panel("panels/f2_phage_code.py", x=92, y=68, w=82.8, h=59)
