"""Colours, figure style and number formatting."""
import re

import matplotlib.pyplot as plt
import pandas as pd
from IPython import get_ipython
from matplotlib.colors import LinearSegmentedColormap

NAVY, GOLD, GOLD_INK, GREY = "#1B3A6B", "#CDC47E", "#B88A2E", "#97A1B0"
RED, GREEN = "#C0392B", "#2E8B57"          # only for wrong / right
CLASS_COLORS = [GREEN, RED]                # OK, NOK
TZ = LinearSegmentedColormap.from_list("tz", ["#FFFFFF", "#8FA3C4", NAVY])
TZ_DIV = LinearSegmentedColormap.from_list("tz_div", [NAVY, "#FFFFFF", GOLD_INK])

DPI = 66                                   # display size of all figures (pixels per inch)

plt.rcParams.update({
    "figure.dpi": DPI, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GREY, "axes.labelcolor": "#333333", "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[NAVY, GOLD_INK, GREY, GOLD]), "legend.frameon": False,
})

try:                                       # sharp figures at a compact size
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("retina")
except Exception:
    pass


def _big_table(frame):
    """Data frames with a larger font."""
    return re.sub(r"<(td|th)\b", r'<\1 style="font-size:17px;padding:6px 12px;white-space:nowrap"', frame.to_html(border=0))


try:
    get_ipython().display_formatter.formatters["text/html"].for_type(pd.DataFrame, _big_table)
except Exception:
    pass


def compact(fig, kind):
    """Display size of a figure that is shown as an encoded picture."""
    width, height = fig.get_size_inches() * DPI
    return {kind: {"width": int(width), "height": int(height)}}


def german(x, digits=0):
    """Number in German format: 98442 -> 98.442"""
    return f"{x:,.{digits}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def percent(x, digits=1):
    """Share between 0 and 1 as a German percentage: 0.975 -> 97,5 %"""
    return german(100 * x, digits) + " %"
