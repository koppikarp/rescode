"""Figure 4: Genome-wide 20,919-transcript human audit, gnomAD CMH, and Pass-2 switches."""
from fignimble import Figure
from style import STYLE

fig = Figure(width=177.8, height=130, style=STYLE)
fig.panel("panels/f4_human_screen.py", x=3, y=2, w=171.8, h=61)
fig.panel("panels/f4_gnomad_cmh.py", x=3, y=67, w=84, h=60)
fig.panel("panels/f4_pass2_switches.py", x=91, y=67, w=83.8, h=60)
