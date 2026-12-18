"""Shared matplotlib style (colour-blind-safe Okabe-Ito subset)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C_MAIN, C_ACCENT, C_GREY, C_SOFT = "#0072B2", "#D55E00", "#6B6B6B", "#009E73"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
