"""Figure 3: Pan-prokaryotic and phage overprinting, Conditioned Shadowing, and Phage P1 switches."""
from fignimble import Figure
from style import STYLE

fig = Figure(width=177.8, height=118, style=STYLE)
fig.panel("panels/f3_phage_prok_dual.py", x=3, y=2, w=84, h=112)
fig.panel("panels/f3_shadowing.py", x=91, y=2, w=83.8, h=54)
fig.panel("panels/f3_p1_switches.py", x=91, y=60, w=83.8, h=54)
