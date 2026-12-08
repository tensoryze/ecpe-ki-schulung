"""Notebook 01: hand-crafted features, simple test rules and all figures."""
import base64
import io
from collections import namedtuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from scipy import ndimage
from skimage.feature import hog

from .data import CLASS_NAMES
from .display import show_gif
from .style import CLASS_COLORS, DPI, GOLD, GOLD_INK, GREEN, GREY, NAVY, RED, TZ, TZ_DIV, german, percent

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
    display({"image/jpeg": base64.b64encode(buffer.getvalue()).decode(), "text/plain": "Figure"},
            metadata={"image/jpeg": {"width": int(Image.open(buffer).width * DPI / 90)}}, raw=True)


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
    show_gif(fig, lambda k: ax.view_init(elev=18, azim=-60 + k * 12), frames=30, interval=220, dpi=90, colors=32)


# ---------------------------------------------------------------- section 7: confusion matrix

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


# ---------------------------------------------------------------- section 6: decision tree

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


UNITS = {OVEREXPOSED: " %", SEAM_AREA: " %", EDGES: " %"}


def _limit(k, value):
    """Threshold of a question in German format, with unit."""
    return german(value, 2 if k in (SYM_LR, SYM_UD) else 1) + UNITS.get(k, "")


def _counts(t, node):
    """Number of OK and NOK training parts in a node."""
    share = t.value[node][0]
    return np.round(share / share.sum() * t.n_node_samples[node]).astype(int)


def show_tree(tree):
    """Draw a trained decision tree with its questions, thresholds and verdicts."""
    t, depth = tree.tree_, tree.get_depth()
    leaves = [n for n in _walk(t) if t.feature[n] < 0]
    place = {n: (k + 0.5, 0) for k, n in enumerate(leaves)}

    def locate(n, level):
        if t.feature[n] < 0:
            place[n] = (place[n][0], level)
        else:
            x = [locate(child, level + 1) for child in (t.children_left[n], t.children_right[n])]
            place[n] = (sum(x) / 2, level)
        return place[n][0]

    locate(0, 0)
    size = 12 if len(leaves) > 4 else 15
    width = max(7, (2.05 if len(leaves) > 4 else 2.8) * len(leaves))
    fig, ax = plt.subplots(figsize=(width, 1.8 * depth + 1.1))
    for n, (x, level) in place.items():
        ok, nok = _counts(t, n)
        if t.feature[n] < 0:
            color, fill = (GREEN, "#E3F1E9") if ok > nok else (RED, "#F6DAD6")
            ax.text(x, -level, f"Urteil {'OK' if ok > nok else 'NOK'}", ha="center", va="bottom", color=color, fontsize=size + 1, fontweight="bold", zorder=4)
            ax.text(x, -level - 0.06, f"{ok} OK, {nok} NOK", ha="center", va="top", color="#333333", fontsize=size - 1, zorder=4)
            ax.add_patch(FancyBboxPatch((x - 0.36, -level - 0.28), 0.72, 0.56, boxstyle="round,pad=0.04", fc=fill, ec=color, lw=1.8, zorder=3, mutation_aspect=0.9))
            continue
        ax.text(x, -level, f"{FEATURE_NAMES[t.feature[n]]}\nüber {_limit(t.feature[n], t.threshold[n])}?", ha="center", va="center", color="white",
                fontsize=size, fontweight="bold", zorder=4, linespacing=1.25, bbox=dict(boxstyle="round,pad=0.5", fc=NAVY, ec="none"))
        for child, answer in ((t.children_left[n], "nein"), (t.children_right[n], "ja")):
            cx, cl = place[child]
            ax.plot([x, cx], [-level, -cl], color=GREY, lw=2, zorder=1)
            ax.text(x + 0.52 * (cx - x), -level + 0.52 * (level - cl), answer, ha="center", va="center", color=NAVY, fontsize=size, zorder=2,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set(xlim=(0, len(leaves)), ylim=(-depth - 0.4, 0.4))
    ax.axis("off")
    plt.tight_layout()
    plt.show()


def _walk(t, node=0):
    """All nodes from left to right."""
    yield node
    if t.feature[node] >= 0:
        yield from _walk(t, t.children_left[node])
        yield from _walk(t, t.children_right[node])


def print_rules(tree):
    """Every path through the tree as one rule."""
    t, rules = tree.tree_, []

    def follow(n, conditions):
        if t.feature[n] < 0:
            rules.append((conditions, _counts(t, n)))
            return
        name, limit = FEATURE_NAMES[t.feature[n]], _limit(t.feature[n], t.threshold[n])
        follow(t.children_left[n], conditions + [f"{name} bis {limit}"])
        follow(t.children_right[n], conditions + [f"{name} über {limit}"])

    follow(0, [])
    for k, (conditions, (ok, nok)) in enumerate(rules, 1):
        verdict = "OK" if ok > nok else "NOK"
        print(f"Regel {k}: Wenn {' und '.join(conditions)}, dann {verdict}.")
        print(f"         Trainingsteile: {ok} OK, {nok} NOK\n")


def explain_verdict(tree, features):
    """Questions and answers for one part."""
    t, n = tree.tree_, 0
    while t.feature[n] >= 0:
        k = t.feature[n]
        yes = features[k] > t.threshold[n]
        print(f"{FEATURE_NAMES[k]} über {_limit(k, t.threshold[n])}?  Wert {_limit(k, features[k])}: {'ja' if yes else 'nein'}")
        n = t.children_right[n] if yes else t.children_left[n]
    ok, nok = _counts(t, n)
    print("Urteil:", "OK" if ok > nok else "NOK")


# ---------------------------------------------------------------- section 8: comparison of all models

def _errors(verdict, y):
    """Number of escapes (NOK released) and false rejects (OK rejected)."""
    verdict = np.asarray(verdict)
    return int(np.sum((verdict == 0) & (y == 1))), int(np.sum((verdict == 1) & (y == 0)))


def compare_models(verdicts, y):
    """Table with the key figures of several models: {name: verdicts}."""
    rows = []
    for verdict in verdicts.values():
        escapes, rejects = _errors(verdict, y)
        found = int(np.sum(y == 1)) - escapes
        rows.append([percent(np.mean(verdict == y)), percent(found / np.sum(y == 1)), percent(found / (found + rejects)), escapes, rejects])
    return pd.DataFrame(rows, index=list(verdicts), columns=["Trefferquote", "Recall", "Precision", "Schlupf", "Pseudoausschuss"])


def plot_models(verdicts, y):
    """Left: share of correct verdicts. Right: number and kind of wrong verdicts."""
    names = list(verdicts)
    hits = np.array([np.mean(v == y) for v in verdicts.values()]) * 100
    errors = np.array([_errors(v, y) for v in verdicts.values()])
    rows = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.62 * len(names) + 1.5), sharey=True)
    bars = left.barh(rows, hits, color=[GREY if n.startswith("immer") else NAVY for n in names], height=0.66)
    left.bar_label(bars, [german(v, 1) + " %" for v in hits], padding=4, fontweight="bold")
    left.set(xlim=(0, 118), xticks=range(0, 101, 25))
    left.set_yticks(rows, names)
    left.invert_yaxis()
    left.set_title("Trefferquote Test (%)", color=NAVY)
    start = np.zeros(len(names))
    for k, (label, color) in enumerate((("Schlupf", RED), ("Pseudoausschuss", GOLD_INK))):
        bars = right.barh(rows, errors[:, k], left=start, color=color, height=0.66, label=label)
        right.bar_label(bars, [v if v > 1 else "" for v in errors[:, k]], label_type="center", color="white", fontweight="bold")
        start += errors[:, k]
    for row, total in zip(rows, start):
        right.text(total + 0.7, row, f"{int(total)} Fehler", va="center", color="#333333")
    right.set(xlim=(0, start.max() * 1.22))
    right.set_title("Falsche Urteile (von %d Testteilen)" % len(y), color=NAVY)
    right.legend(loc="lower right")
    for ax in (left, right):
        ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    plt.show()
