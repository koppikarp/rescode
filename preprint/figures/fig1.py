"""Figure 1: RESCODE unified architecture, exact transfer-matrix speedup, adversarial ROC, and power horizon."""
from fignimble import Figure
from style import STYLE

fig = Figure(width=177.8, height=130, style=STYLE)
fig.panel("panels/f1_architecture.py", x=3, y=2, w=171.8, h=40)
fig.panel("panels/f1_tm_speed.py", x=3, y=46, w=54, h=81)
fig.panel("panels/f1_roc_cis.py", x=61, y=46, w=56, h=81)
fig.panel("panels/f1_power_horizon.py", x=121, y=46, w=53.8, h=81)
