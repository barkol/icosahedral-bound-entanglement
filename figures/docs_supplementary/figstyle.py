import sys as _s, os as _o
_p = _o.path.dirname(_o.path.abspath(__file__))
while not _o.path.exists(_o.path.join(_p, 'fig9.py')): _p = _o.path.dirname(_p)
_s.path.insert(0, _p)
import fig9 as F9
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared figure design system for the monodromy manuscript.
LaTeX/Computer-Modern text, Wong colour-blind-safe palette with fixed semantic
roles, IOP column widths, clean minimalist axes. Import and call apply().
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Wong colour-blind-safe palette, fixed semantic roles -------------------
INK   = "#1a1a1a"      # text / axes
GREY  = F9.GREY      # secondary / demoted (real loop, reference)
FAINT = "#dcdcdc"      # guides / full-loop outline
BRANCH = [F9.ORANGE, F9.BLUE, F9.GREEN, F9.PINK, F9.YELLOW]  # eigenvalue branches k=0,1,2,...
CRE   = F9.PINK      # Re c (control, reddish purple)
CIM   = F9.SKY      # Im c (control, sky blue)
LOOP  = F9.GREEN      # complex feedback-phase loop (bluish green)
EPCOL = "#1a1a1a"      # exceptional point marker
ACCENT= F9.ORANGE      # highlight / dominant
GAIN  = F9.ORANGE      # gain-dominant
POS   = F9.BLUE; NEG = F9.ORANGE

# ---- IOP figure widths (inches) ---------------------------------------------
COL1 = 3.386           # single column  (8.6 cm)
COL15 = 5.0            # 1.5 column
COL2 = 6.772           # double column  (17.2 cm)

def apply():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}\usepackage{xcolor}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.4,
        "axes.linewidth": 0.7, "lines.linewidth": 1.6,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "figure.dpi": 150, "savefig.dpi": 400,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.axisbelow": True,
    })

def panel(ax, letter, dx=-0.02, dy=1.04, **kw):
    """Bold (a) panel label in axes-fraction coords, upper-left."""
    ax.text(dx, dy, rf"\textbf{{({letter})}}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=F9.FS, **kw)

def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return ax
