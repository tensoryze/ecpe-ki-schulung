"""Notebook 03: hand-crafted features, simple test rules and all figures."""
import base64
import io
from collections import namedtuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import ListedColormap
from scipy import ndimage
from skimage.feature import hog

from .data import CLASS_NAMES
from .display import show_gif
from .style import CLASS_COLORS, GOLD, GOLD_INK, GREEN, GREY, NAVY, RED, TZ, TZ_DIV, german, percent

FEATURE_NAMES = ["Helligkeit", "Übersteuert", "Nahtfläche", "Symmetrie l/r", "Symmetrie o/u", "Kanten", "Textur", "Umfeld"]
BRIGHTNESS, OVEREXPOSED, SEAM_AREA, SYM_LR, SYM_UD, EDGES, TEXTURE, SURROUND = range(8)
HOG_ARGS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

_rows, _cols = np.mgrid[:128, :128]
BORDER = (_cols < 22) | (_cols >= 106) | (_rows < 14) | (_rows >= 118)   # image border without seam
SEAM = (slice(32, 104), slice(32, 96))                                   # centre of the seam
MARKERS = ["o", "s"]                                                     # OK, NOK
REGIONS = ListedColormap(["#D5E9DD", "#F3D6D2"])                         # decision areas OK, NOK
BAR_COLORS = [GREY, GOLD_INK, NAVY]


# ---------------------------------------------------------------- features

def seam_mask(image):
    """Largest connected bright area, holes filled."""
    regions, count = ndimage.label(cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2) > 45)
    if count == 0:
        return np.zeros(image.shape, bool)
    return ndimage.binary_fill_holes(regions == np.bincount(regions.ravel())[1:].argmax() + 1)


def fine_structure(image):
    """Image minus its smoothed copy: only the fine structure is left."""
    image = image.astype(np.float32)
    return image - cv2.GaussianBlur(image, (0, 0), 2)


def hand_features(image):
    """The eight features of one image (128 x 128), in the order of FEATURE_NAMES."""
    img = image.astype(np.float32)
    smooth = cv2.GaussianBlur(img, (0, 0), 1)
    edges = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    sym_lr = np.corrcoef(img.ravel(), np.fliplr(img).ravel())[0, 1]
    sym_ud = np.corrcoef(img.ravel(), np.flipud(img).ravel())[0, 1]
    return [img.mean(), (img >= 250).mean() * 100, seam_mask(image).mean() * 100, sym_lr, sym_ud,
            (edges > 60).mean() * 100, fine_structure(image)[SEAM].std(), img[BORDER].std()]


def all_hand_features(images):
    """Feature table: one row per image, one column per feature."""
    return np.array([hand_features(image) for image in images])


def all_hog_features(images):
    """HOG numbers of all images: one row per image, 1,764 columns."""
    return np.array([hog(image, **HOG_ARGS) for image in images])


def all_pixels(images, size=32):
    """Images shrunk to size x size, one row per image, values 0 to 1."""
    small = [cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA) for image in images]
    return np.array(small).reshape(len(images), -1).astype(np.float32) / 255


def change_light(images, factor):
    """Same parts, different lamp: multiply all grey values, clip at 255."""
    return np.clip(images.astype(np.float32) * factor, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- rule with one threshold

Rule = namedtuple("Rule", "accuracy threshold nok_above")


def best_rule(values, y):
    """Try 99 thresholds in both directions and keep the one with most correct verdicts."""
    candidates = np.quantile(values, np.linspace(0.01, 0.99, 99))
    return max(Rule(np.mean(_verdict(values, t, side) == y), t, side) for t in candidates for side in (1, -1))


def _verdict(values, threshold, nok_above):
    return ((values > threshold) if nok_above == 1 else (values <= threshold)).astype(int)


def apply_rule(values, rule):
    """Verdict of a rule: 0 = OK, 1 = NOK."""
    return _verdict(values, rule.threshold, rule.nok_above)


# ---------------------------------------------------------------- small drawing helpers

def _color(y):
    return CLASS_COLORS[int(y)]


def _scatter(ax, points, y, size=20, alpha=0.75):
    """Points of both classes: green circles OK, red squares NOK."""
    for c in range(2):
        ax.scatter(points[y == c, 0], points[y == c, 1], s=size, alpha=alpha, color=CLASS_COLORS[c], marker=MARKERS[c],
                   edgecolor="white", linewidth=0.4, label=CLASS_NAMES[c])


def _class_hist(ax, values, y, bins, alpha=0.55):
    for c in range(2):
        ax.hist(values[y == c], bins=bins, color=CLASS_COLORS[c], alpha=alpha, label=CLASS_NAMES[c])


def _grey(ax, image, title="", color=NAVY, **kwargs):
    ax.imshow(image, cmap="gray", **{"vmin": 0, "vmax": 255, **kwargs})
    ax.set_title(title, color=color)
    ax.axis("off")


def _comma(*axes):
    """Tick labels with a decimal comma."""
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def _show_photo(fig):
    """Show a figure with many photos as JPEG (small file, true colours)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpg", dpi=90, bbox_inches="tight", pil_kwargs={"quality": 90, "subsampling": 0})
    plt.close(fig)
    display({"image/jpeg": base64.b64encode(buffer.getvalue()).decode(), "text/plain": "Figure"}, raw=True)


# ---------------------------------------------------------------- section 2: features

def feature_table(images, names):
    """Table with the eight features of a few images."""
    table = pd.DataFrame([[german(v, 2 if k in (SYM_LR, SYM_UD) else 1) for k, v in enumerate(hand_features(image))]
                          for image in images], index=names, columns=FEATURE_NAMES)
    return table


def show_features(images, y):
    """Top: seam outline and overexposed pixels. Bottom: fine structure inside the seam."""
    fig, axes = plt.subplots(2, len(images), figsize=(2.15 * len(images), 5.2))
    red = ListedColormap([RED])
    for (top, bottom), image, c in zip(axes.T, images, y):
        f = hand_features(image)
        _grey(top, image, f"{CLASS_NAMES[c]}\nÜbersteuert {german(f[OVEREXPOSED], 1)} %", _color(c))
        top.contour(seam_mask(image), [0.5], colors=[GOLD], linewidths=2)
        top.imshow(np.ma.masked_where(image < 250, np.ones_like(image)), cmap=red)
        _grey(bottom, fine_structure(image), f"Textur {german(f[TEXTURE], 1)}", vmin=-30, vmax=30)
        bottom.add_patch(plt.Rectangle((32, 32), 64, 72, fill=False, ec=GOLD, lw=1.5))
    plt.tight_layout()
    _show_photo(fig)


def plot_threshold(values, y, threshold, nok_above=False, name="Textur"):
    """Histogram of one feature, the threshold and the number of correct verdicts."""
    verdict = _verdict(values, threshold, 1 if nok_above else -1)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    low, high = np.quantile(values, [0.002, 0.998])
    _class_hist(ax, values, y, np.linspace(low, high, 36))
    ax.axvline(threshold, color=NAVY, lw=3)
    ax.axvspan(*((threshold, high) if nok_above else (low, threshold)), color=RED, alpha=0.06)
    top = ax.get_ylim()[1] * 1.22
    ax.set_ylim(0, top)
    left, right = ("OK", "NOK") if nok_above else ("NOK", "OK")
    ax.text(threshold - 0.012 * (high - low), top * 0.91, f"Urteil {left}", ha="right", color=CLASS_COLORS[left == "NOK"], fontweight="bold")
    ax.text(threshold + 0.012 * (high - low), top * 0.91, f"Urteil {right}", ha="left", color=CLASS_COLORS[right == "NOK"], fontweight="bold")
    ax.set_xlim(low, high)
    ax.set_xlabel(name)
    ax.set_ylabel("Anzahl Teile")
    ax.legend(title="Label", loc="upper right")
    right_count = int(np.sum(verdict == y))
    ax.set_title(f"Schwelle {german(threshold, 1)}:  {right_count} von {len(y)} richtig ({percent(right_count / len(y))}),  "
                 f"Schlupf {np.sum((verdict == 0) & (y == 1))},  Pseudoausschuss {np.sum((verdict == 1) & (y == 0))}", color=NAVY)
    plt.tight_layout()
    plt.show()


def animate_threshold(values, y, name="Textur"):
    """The threshold moves through the histogram; right: share of correct verdicts."""
    steps = np.linspace(*np.quantile(values, [0.01, 0.99]), 22)
    acc = [100 * np.mean(_verdict(values, t, -1) == y) for t in steps]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    _class_hist(a, values, y, np.linspace(*np.quantile(values, [0.002, 0.998]), 34))
    a.set(xlabel=name, ylabel="Anzahl Teile")
    a.legend(title="Label")
    line = a.axvline(steps[0], color=NAVY, lw=3)
    b.set(xlabel=f"Schwelle für {name}", ylabel="Trefferquote (%)", xlim=a.get_xlim(), ylim=(40, 92))
    b.grid(alpha=0.3)
    curve, = b.plot([], [], "o-", color=NAVY, lw=2, ms=5)
    point, = b.plot([], [], "o", color=GOLD_INK, ms=12)
    title = a.set_title("", color=NAVY)
    b.set_title("Suche nach der besten Schwelle", color=NAVY)
    plt.tight_layout()

    best = int(np.argmax(acc))
    order = [best] * 5 + list(range(len(steps)))         # starts with the best threshold and the whole curve

    def update(frame):
        k = order[frame]
        end = len(steps) if frame < 5 else k + 1
        line.set_xdata([steps[k]] * 2)
        curve.set_data(steps[:end], acc[:end])
        point.set_data([steps[k]], [acc[k]])
        title.set_text(f"Schwelle {german(steps[k], 1)}: {german(acc[k], 0)} % richtig")

    show_gif(fig, update, frames=len(order), interval=300, dpi=90)


def plot_all_rules(F, y, rules):
    """Histogram and best threshold of every feature."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4))
    for k, ax in enumerate(axes.flat):
        _class_hist(ax, F[:, k], y, np.linspace(*np.quantile(F[:, k], [0.005, 0.995]), 28))
        ax.axvline(rules[k].threshold, color=NAVY, lw=3)
        ax.set_yticks([])
        _comma(ax)
        ax.set_title(FEATURE_NAMES[k], color=NAVY)
    axes[0, 0].legend()
    plt.tight_layout()
    plt.show()


def plot_rule_accuracy(accuracy, baseline):
    """Share of correct test verdicts per rule."""
    order = np.argsort(accuracy)
    fig, ax = plt.subplots(figsize=(10, 4))
    values = [accuracy[k] * 100 for k in order]
    bars = ax.barh([FEATURE_NAMES[k] for k in order], values, height=0.7,
                   color=[NAVY if v > baseline * 100 + 3 else GREY for v in values])
    ax.bar_label(bars, [f"{german(v, 0)} %" for v in values], label_type="center", color="white", fontweight="bold")
    ax.axvline(baseline * 100, color=GOLD_INK, lw=2, ls="--")
    ax.text(baseline * 100 + 1.5, -0.05, f"Urteil immer NOK: {percent(baseline, 0)}", color=GOLD_INK, va="center", fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Trefferquote Test (%)")
    ax.set_title("Trefferquote je Prüfregel", color=NAVY)
    plt.tight_layout()
    plt.show()


def animate_light_rule(images, y, rule, example=60):
    """Same test parts under changing light; the threshold stays where it was."""
    lights = np.r_[np.arange(100, 59, -5), np.arange(60, 151, 10), np.arange(140, 99, -10)] / 100
    texture = [np.array([hand_features(image)[TEXTURE] for image in change_light(images, s)]) for s in lights]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 2]})
    picture = a.imshow(images[example], cmap="gray", vmin=0, vmax=255)
    a.axis("off")
    title_a = a.set_title("", color=NAVY)
    bins = np.linspace(4, 25, 40)

    def update(k):
        picture.set_data(change_light(images[example], lights[k]))
        title_a.set_text(f"Licht {german(100 * lights[k])} %")
        verdict = apply_rule(texture[k], rule)
        b.clear()
        _class_hist(b, texture[k], y, bins)
        b.axvline(rule.threshold, color=NAVY, lw=3)
        b.set(xlim=(4, 25), xticks=range(5, 26, 5), ylim=(0, 24), xlabel="Textur", ylabel="Anzahl Teile")
        b.text(rule.threshold - 0.3, 22, "Urteil NOK", ha="right", color=RED, fontweight="bold")
        b.text(rule.threshold + 0.3, 22, "Urteil OK", color=GREEN, fontweight="bold")
        b.legend(title="Label", loc="center right")
        b.set_title(f"Schlupf {np.sum((verdict == 0) & (y == 1))} von {np.sum(y == 1)},  "
                    f"Pseudoausschuss {np.sum((verdict == 1) & (y == 0))} von {np.sum(y == 0)}", color=NAVY)

    update(0)
    plt.tight_layout()
    show_gif(fig, update, frames=len(lights), interval=450, dpi=90)


def show_hog(images, y):
    """Images and their edge directions per cell."""
    fig, axes = plt.subplots(2, len(images), figsize=(2.15 * len(images), 4.9))
    for (top, bottom), image, c in zip(axes.T, images, y):
        _, picture = hog(image, visualize=True, **HOG_ARGS)
        _grey(top, image, CLASS_NAMES[c], _color(c))
        bottom.imshow(picture, cmap="gray", vmax=np.quantile(picture, 0.99))
        bottom.axis("off")
    plt.tight_layout()
    _show_photo(fig)


# ---------------------------------------------------------------- section 3: feature space

def plot_feature_space(F, y, pairs, names=FEATURE_NAMES):
    """One scatter plot per pair of features."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.2 * len(pairs), 4.7), squeeze=False)
    for ax, (a, b) in zip(axes[0], pairs):
        _scatter(ax, F[:, [a, b]], y)
        ax.set_xlabel(names[a])
        ax.set_ylabel(names[b])
        ax.set_title(f"{names[a]} und {names[b]}", color=NAVY)
        ax.legend(frameon=True, framealpha=0.9)
    plt.tight_layout()
    plt.show()


def animate_3d(F, y, features=(TEXTURE, OVEREXPOSED, SYM_UD)):
    """Three features as a rotating point cloud."""
    low, high = np.quantile(F[:, features], [0.005, 0.995], axis=0)
    inside = ((F[:, features] >= low) & (F[:, features] <= high)).all(axis=1)
    fig = plt.figure(figsize=(6.4, 5.2))
    ax = fig.add_subplot(projection="3d")
    for c in range(2):
        ax.scatter(*F[inside & (y == c)][:, features].T, s=15, color=CLASS_COLORS[c], marker=MARKERS[c], alpha=1,
                   edgecolor="white", linewidth=0.3, label=CLASS_NAMES[c])
    for axis, k, a, b in zip("xyz", features, low, high):
        getattr(ax, f"set_{axis}label")(FEATURE_NAMES[k], labelpad=6)
        getattr(ax, f"set_{axis}lim")(a, b)
        getattr(ax, f"{axis}axis").set_pane_color((0.97, 0.97, 0.98, 1))
        getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        ax.tick_params(axis=axis, labelsize=9)
    ax.legend(loc="upper left", markerscale=2)
    fig.subplots_adjust(0, 0.05, 0.93, 1)
    show_gif(fig, lambda k: ax.view_init(elev=18, azim=-60 + k * 18), frames=20, interval=220, dpi=90, colors=32)


# ---------------------------------------------------------------- section 5: k nearest neighbours

def plot_neighbors_2d(points, y, new_point, nearest, names=("Textur", "Übersteuert")):
    """All training parts (left) and a zoom on the new part with its neighbours (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5))
    for ax in axes:
        _scatter(ax, points, y, size=26)
        ax.set(xlabel=f"{names[0]} (standardisiert)", ylabel=f"{names[1]} (standardisiert)")
    radius = np.abs(points[nearest] - new_point).max() * 1.9
    axes[0].add_patch(plt.Rectangle(new_point - radius, 2 * radius, 2 * radius, fill=False, ec=NAVY, lw=2))
    for p in points[nearest]:
        axes[1].plot(*zip(new_point, p), color=NAVY, lw=1.2, zorder=1)
    _scatter(axes[1], points[nearest], y[nearest], size=130, alpha=1)
    for ax, size in zip(axes, (14, 24)):
        ax.plot(*new_point, "*", color=GOLD_INK, ms=size, mec="white", zorder=5)
    axes[0].legend(*[v[:2] for v in axes[0].get_legend_handles_labels()], frameon=True, loc="upper right", markerscale=1.6)
    axes[1].set_xlim(new_point[0] - radius, new_point[0] + radius)
    axes[1].set_ylim(new_point[1] - radius, new_point[1] + radius)
    axes[0].set_title("Alle Trainingsteile, Stern: neues Teil", color=NAVY)
    votes = int(np.sum(y[nearest]))
    axes[1].set_title(f"Vergrößerung: {len(nearest)} nächste Nachbarn, {len(nearest) - votes} OK und {votes} NOK", color=NAVY)
    _comma(*axes)
    plt.tight_layout()
    plt.show()


def animate_knn(models, P_train, y_train, scores_train, scores_val):
    """Decision areas of k-NN for growing k."""
    ks = list(models)
    gx, gy = np.meshgrid(np.linspace(-2.8, 3.2, 180), np.linspace(-2.2, 3.2, 180))
    areas = [models[k].predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape) for k in ks]
    fig, ax = plt.subplots(figsize=(7.4, 5))
    picture = ax.imshow(areas[0], extent=(-2.8, 3.2, -2.2, 3.2), origin="lower", cmap=REGIONS, vmin=0, vmax=1, aspect="auto")
    _scatter(ax, P_train, y_train, size=18, alpha=1)
    ax.set(xlim=(-2.8, 3.2), ylim=(-2.2, 3.2), xlabel="Textur (standardisiert)", ylabel="Übersteuert (standardisiert)")
    ax.legend(loc="upper right", frameon=True, markerscale=1.8)
    title = ax.set_title(" ", color=NAVY)
    plt.tight_layout()

    def update(i):
        picture.set_data(areas[i])
        title.set_text(f"k = {ks[i]}:  Training {percent(scores_train[i], 0)},  Validierung {percent(scores_val[i], 0)}")

    show_gif(fig, update, frames=len(ks), interval=1100, dpi=90)


def plot_k_curve(ks, scores_train, scores_val):
    """Share of correct verdicts over k."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    x = np.arange(len(ks))
    ax.plot(x, np.array(scores_train) * 100, "o-", color=GREY, lw=2)
    ax.plot(x, np.array(scores_val) * 100, "o-", color=NAVY, lw=2.5)
    best = int(np.argmax(scores_val))
    ax.plot(best, scores_val[best] * 100, "o", ms=15, mfc="none", mec=GOLD_INK, mew=2.5)
    ax.text(best, scores_val[best] * 100 + 2.2, f"bestes k: {ks[best]}", color=GOLD_INK, ha="center", fontweight="bold")
    ax.text(0.15, scores_train[0] * 100 - 0.3, "Training", color="#6B7686", fontweight="bold")
    ax.text(0.1, scores_val[0] * 100 - 2.3, "Validierung", color=NAVY, fontweight="bold")
    ax.set_xticks(x, ks)
    ax.set(xlabel="Anzahl Nachbarn k", ylabel="Trefferquote (%)", ylim=(79, 102))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def show_neighbors(X_test, y_test, X_train, y_train, queries, nearest):
    """Test images (left, framed) and their five most similar training images."""
    fig, axes = plt.subplots(len(queries), 6, figsize=(11, 1.98 * len(queries) + 0.3))
    for row, q, neighbors in zip(axes, queries, nearest):
        votes = int(np.sum(y_train[neighbors]))
        verdict = int(votes > len(neighbors) / 2)
        _grey(row[0], X_test[q], f"Test: {CLASS_NAMES[y_test[q]]}, Urteil: {CLASS_NAMES[verdict]}", GREEN if verdict == y_test[q] else RED)
        row[0].title.set_fontsize(10)
        row[0].add_patch(plt.Rectangle((0, 0), 127, 127, fill=False, ec=GOLD_INK, lw=5))
        for ax, i in zip(row[1:], neighbors):
            _grey(ax, X_train[i], CLASS_NAMES[y_train[i]], _color(y_train[i]))
            ax.title.set_fontsize(10)
    plt.tight_layout()
    _show_photo(fig)


# ---------------------------------------------------------------- sections 6 and 7: comparison, weights

def plot_comparison(table, baseline):
    """Bars: share of correct test verdicts per feature set (columns) and method (rows)."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    width = 0.27
    for j, (method, row) in enumerate(table.iterrows()):
        bars = ax.bar(np.arange(len(row)) + (j - 1) * width, row * 100, width * 0.94, color=BAR_COLORS[j], label=method)
        ax.bar_label(bars, [german(v * 100, 1) for v in row], padding=2)
    ax.axhline(baseline * 100, color=GOLD_INK, ls="--", lw=2)
    ax.text(-0.46, baseline * 100 - 2, "immer\nNOK", color=GOLD_INK, ha="right", va="top", fontweight="bold")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set(xlim=(-0.75, table.shape[1] - 0.5), ylim=(0, 122), yticks=range(0, 101, 20), ylabel="Trefferquote Test (%)")
    ax.legend(ncol=3, loc="upper center")
    plt.tight_layout()
    plt.show()


def plot_light_curves(lights, curves, baseline):
    """Share of correct verdicts over the brightness of the test images."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for (name, values), color, marker in zip(curves.items(), [GOLD_INK, NAVY, GREY], "osD"):
        ax.plot(np.array(lights) * 100, np.array(values) * 100, "-", marker=marker, lw=2.5, color=color, label=name)
    ax.axhline(baseline * 100, color="#555555", ls="--", lw=1)
    ax.text(30, baseline * 100 - 2, "immer NOK", color="#555555", va="top")
    ax.axvline(100, color=GREY, lw=1, ls=":")
    ax.text(101, 28, "Licht im Training", color="#6B7686")
    ax.set(ylim=(25, 103), xlabel="Helligkeit der Testbilder (%)", ylabel="Trefferquote Test (%)")
    ax.grid(alpha=0.3)
    ax.legend(title="SVM mit", loc="lower right", bbox_to_anchor=(1, 0.08))
    plt.tight_layout()
    plt.show()


def plot_weights(weights, names=FEATURE_NAMES):
    """Weights of the eight features as bars."""
    order = np.argsort(weights)
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    values = np.array(weights)[order]
    bars = ax.barh([names[k] for k in order], values, color=[GOLD_INK if v > 0 else NAVY for v in values])
    ax.bar_label(bars, [german(v, 2).replace("-", "\u2212") for v in values], padding=4)
    ax.axvline(0, color=GREY, lw=1)
    limit = np.abs(values).max() * 1.2
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Gewicht:   links spricht ein hoher Wert für OK, rechts für NOK")
    ax.xaxis.set_major_formatter(lambda v, _: german(v, 1).replace("-", "\u2212"))
    plt.tight_layout()
    plt.show()


def show_weights(weights, images, scores, y):
    """Pixel weights as a stencil, on the mean image, and the two clearest verdicts."""
    m = np.abs(weights).max()
    axis = np.linspace(0, 127, weights.shape[0])
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    axes[0].imshow(weights, cmap=TZ_DIV, vmin=-m, vmax=m)
    axes[0].set_title("Gewichte\nGold NOK, Navy OK", color=NAVY)
    axes[0].axis("off")
    _grey(axes[1], images.mean(0), "Stärkste Gewichte\nauf dem Mittelwertbild")
    axes[1].contour(axis, axis, weights, levels=[0.5 * m], colors=[GOLD], linewidths=3)
    axes[1].contour(axis, axis, weights, levels=[-0.5 * m], colors=["#6C93E0"], linewidths=3, linestyles="-")
    for ax, i, name in ((axes[2], scores.argmin(), "OK"), (axes[3], scores.argmax(), "NOK")):
        _grey(ax, images[i], f"Deutlichstes {name}\n(Label: {CLASS_NAMES[y[i]]})", _color(y[i]))
    plt.tight_layout()
    _show_photo(fig)


# ---------------------------------------------------------------- section 8: confusion matrix

def plot_confusion(matrices):
    """One or more confusion matrices side by side: {title: matrix}."""
    notes = [["richtig\nfreigegeben", "Pseudo-\nausschuss"], ["Schlupf", "richtig\naussortiert"]]
    fills = [["#E3F1E9", "#FBEBD3"], ["#F6DAD6", "#E3F1E9"]]
    inks = [[GREEN, GOLD_INK], [RED, GREEN]]
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.3 * len(matrices), 4.5), squeeze=False)
    for ax, (title, cm) in zip(axes[0], matrices.items()):
        for (i, j), v in np.ndenumerate(cm):
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=fills[i][j]))
            ax.text(j, i - 0.12, v, ha="center", va="center", fontsize=24, fontweight="bold", color=inks[i][j])
            ax.text(j, i + 0.25, notes[i][j], ha="center", va="center", fontsize=11, color="#333333")
        ax.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5), xlabel="Urteil des Modells", ylabel="Label", aspect="equal")
        ax.set_xticks(range(2), CLASS_NAMES)
        ax.set_yticks(range(2), CLASS_NAMES)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{title}\n{np.trace(cm)} von {cm.sum()} richtig", color=NAVY)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 9: blending

def animate_blend(mean_ok, mean_nok):
    """Blend the mean OK image into the mean NOK image."""
    alphas = np.r_[0, 0, np.linspace(0, 1, 11), 1, 1, np.linspace(1, 0, 11)[1:-1]]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
    _grey(axes[0], mean_ok, "Mittelwert OK", "#333333")
    _grey(axes[2], mean_nok, "Mittelwert NOK", "#333333")
    picture = axes[1].imshow(mean_ok, cmap="gray", vmin=0, vmax=255)
    axes[1].axis("off")
    title = axes[1].set_title(" ", color="#333333")
    plt.tight_layout()

    def update(k):
        picture.set_data((1 - alphas[k]) * mean_ok + alphas[k] * mean_nok)
        title.set_text(f"{percent(1 - alphas[k], 0)} OK + {percent(alphas[k], 0)} NOK")

    show_gif(fig, update, frames=len(alphas), interval=160, dpi=90)


def show_difference(mean_ok, mean_nok):
    """Difference of the two mean images."""
    diff = mean_nok - mean_ok
    m = np.abs(diff).max()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    shown = ax.imshow(diff, cmap=TZ_DIV, vmin=-m, vmax=m)
    bar = fig.colorbar(shown, ax=ax, fraction=0.046)
    bar.outline.set_visible(False)
    bar.set_label("Unterschied in Grauwerten")
    ax.set_title("NOK minus OK", color=NAVY)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 10: PCA and t-SNE

def show_patterns(pca, count=16):
    """The first basic patterns of the PCA."""
    size = int(np.sqrt(pca.components_.shape[1]))
    fig, axes = plt.subplots(2, count // 2, figsize=(13, 4.2))
    for i, ax in enumerate(axes.flat):
        pattern = pca.components_[i].reshape(size, size)
        m = np.abs(pattern).max()
        ax.imshow(pattern, cmap=TZ_DIV, vmin=-m, vmax=m)
        ax.set_title(f"Muster {i + 1}", color=NAVY, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_explained(pca):
    """Explained variance over the number of patterns."""
    total = np.cumsum(pca.explained_variance_ratio_) * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(np.arange(1, len(total) + 1), total, color=NAVY, lw=2.5)
    for target in (50, 80, 90):
        n = int(np.argmax(total >= target)) + 1
        ax.plot(n, total[n - 1], "o", color=GOLD_INK, ms=9)
        ax.text(n + 4, total[n - 1] - 6, f"{n} Muster: {target} %", color=GOLD_INK, fontweight="bold")
    ax.set(xlabel="Anzahl Grundmuster", ylabel="erklärte Streuung (%)", ylim=(0, 102), xlim=(0, len(total)))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def animate_reconstruction(pca, pixels):
    """Rebuild images from a growing number of patterns."""
    steps = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 200]
    size = int(np.sqrt(pixels.shape[1]))
    codes = pca.transform(pixels)
    fig, axes = plt.subplots(2, len(pixels), figsize=(1.6 * len(pixels), 3.9))
    pictures = []
    for (top, bottom), p in zip(axes.T, pixels):
        _grey(top, p.reshape(size, size), vmax=1)
        pictures.append(bottom.imshow(np.zeros((size, size)), cmap="gray", vmin=0, vmax=1))
        bottom.axis("off")
    fig.text(0.012, 0.69, "Original", rotation=90, va="center", color=NAVY, fontweight="bold")
    fig.text(0.012, 0.25, "Nachbau", rotation=90, va="center", color=NAVY, fontweight="bold")
    title = fig.suptitle(" ", color=NAVY, fontweight="bold")
    plt.tight_layout(rect=(0.03, 0, 1, 1))

    def update(k):
        n = steps[k]
        for picture, p in zip(pictures, codes[:, :n] @ pca.components_[:n] + pca.mean_):
            picture.set_data(np.clip(p.reshape(size, size), 0, 1))
        title.set_text("Nachbau: nur Mittelwertbild" if n == 0 else f"Nachbau: Mittelwertbild und {n} Grundmuster")

    show_gif(fig, update, frames=len(steps), interval=700, dpi=90, colors=48)


def plot_embeddings(embeddings, y):
    """Point clouds side by side: {title: N x 2 array}."""
    fig, axes = plt.subplots(1, len(embeddings), figsize=(6.2 * len(embeddings), 4.9), squeeze=False)
    for ax, (title, Z) in zip(axes[0], embeddings.items()):
        _scatter(ax, Z, y, size=22)
        ax.set_title(title, color=NAVY)
        ax.set(xticks=[], yticks=[])
        ax.legend(frameon=True)
    plt.tight_layout()
    plt.show()


def show_map(Z, y, images, count=90, size=0.36):
    """Map of images: every picture sits where its point lies; frame colour = class."""
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage
    span = np.ptp(Z, axis=0)
    chosen = []
    for i in np.random.default_rng(0).permutation(len(Z)):
        if all((np.abs(Z[i] - Z[j]) / span > (0.066, 0.1)).any() for j in chosen) and len(chosen) < count:
            chosen.append(i)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(*Z.T, s=1, alpha=0)
    for i in chosen:
        box = AnnotationBbox(OffsetImage(images[i], zoom=size, cmap="gray"), Z[i], pad=0.12, frameon=True,
                             bboxprops=dict(edgecolor=_color(y[i]), lw=2.5))
        ax.add_artist(box)
    ax.margins(0.04)
    ax.axis("off")
    plt.tight_layout()
    _show_photo(fig)


# ---------------------------------------------------------------- section 11: overfitting

def plot_depth(depths, scores_train, scores_val):
    """Share of correct verdicts over the depth of the tree."""
    train, val = np.array(scores_train) * 100, np.array(scores_val) * 100
    best = int(np.argmax(val))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(depths, train, "o-", color=GOLD_INK, lw=2.5)
    ax.plot(depths, val, "o-", color=NAVY, lw=2.5)
    ax.fill_between(depths, val, train, color=GREY, alpha=0.18)
    ax.text(depths[-1], train[-1] - 2.6, "Training", color=GOLD_INK, ha="right", fontweight="bold")
    ax.text(depths[-1], val[-1] - 2.6, "Validierung", color=NAVY, ha="right", fontweight="bold")
    ax.text(0.82 * depths[-1], (train[-1] + val[-1]) / 2, "Lücke: Überanpassung", ha="center", va="center", color="#555555")
    ax.plot(depths[best], val[best], "o", ms=16, mfc="none", mec=NAVY, mew=2)
    ax.annotate(f"beste Validierung:\nTiefe {depths[best]}", (depths[best], val[best]), (depths[best] + 0.3, val[best] - 12),
                color=NAVY, ha="left", arrowprops=dict(arrowstyle="-", color=NAVY))
    ax.set(xlabel="Tiefe des Baums (Anzahl Fragen nacheinander)", ylabel="Trefferquote (%)", ylim=(70, 103))
    ax.set_xticks(depths)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
