"""Colours, figure style and number formatting."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

NAVY, GOLD, GOLD_INK, GREY = "#1B3A6B", "#CDC47E", "#B88A2E", "#97A1B0"
RED, GREEN = "#C0392B", "#2E8B57"          # only for wrong / right
CLASS_COLORS = [GREEN, RED]                # OK, NOK
TZ = LinearSegmentedColormap.from_list("tz", ["#FFFFFF", "#8FA3C4", NAVY])
TZ_DIV = LinearSegmentedColormap.from_list("tz_div", [NAVY, "#FFFFFF", GOLD_INK])

plt.rcParams.update({
    "figure.dpi": 90, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GREY, "axes.labelcolor": "#333333", "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[NAVY, GOLD_INK, GREY, GOLD]), "legend.frameon": False,
})


def german(x, digits=0):
    """Number in German format: 98442 -> 98.442"""
    return f"{x:,.{digits}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def percent(x, digits=1):
    """Share between 0 and 1 as a German percentage: 0.975 -> 97,5 %"""
    return german(100 * x, digits) + " %"
