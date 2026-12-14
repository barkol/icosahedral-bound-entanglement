import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
# -*- coding: utf-8 -*-
"""Common: style (Wong, LaTeX, Computer Modern), panel tags (paneltags.py), SI table parser.
Data is NOT computed during plotting: each script writes figures/data/<script>.npz (compute-if-missing), and the plotting layer only loads it.
Source of numbers: tables in czesc_II_SI/baza_SI.tex (the same numbers that sprawdz.py attaches to JSON calculations; SI text and figure share one source)."""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
import paneltags
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
WONG = dict(black="#000000", orange=F9.YELLOW, sky=F9.SKY, green=F9.GREEN, yellow=F9.T(.60), blue=F9.BLUE, verm=F9.ORANGE, purple=F9.PINK)
def style():
    fs.apply()
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "savefig.bbox": "standard", "savefig.pad_inches": 0.0})
def table_rows(tex, label):
    """Table rows with \\label{label}: list of cell lists (TeX text, without \\\\)."""
    i = tex.index("\\label{%s}" % label); j = tex.index("\\end{tabular}", i)
    blk = tex[tex.index("\\midrule", i):j]
    rows = []
    for ln in blk.split("\n"):
        ln = ln.strip()
        if not ln or ln.startswith("\\midrule") or ln.startswith("\\bottomrule") or ln.startswith("\\toprule"): continue
        ln = ln.rstrip("\\").strip()
        if "&" not in ln: continue
        rows.append([c.strip() for c in ln.split("&")])
    return rows
def num(s):
    """First number from a TeX cell ($-5.2$, $1.0211$, $2.3 \\times 10^{-3}$, +0.0008)."""
    s = s.replace("$", "").replace("\\,", "").replace("{,}", "").replace("\\!", "")
    m = re.search(r"([+-]?)\s*(\d+\.?\d*)(?:\s*\\times\s*10\^\{([+-]?\d+)\})?", s)
    v = float(m.group(2)) * (10 ** int(m.group(3)) if m.group(3) else 1)
    return -v if m.group(1) == "-" else v
def nums(s):
    return [float(x.replace("{,}", "")) for x in re.findall(r"-?\d+\.\d+|-?\d+", s.replace("$", "").replace("−", "-"))]
