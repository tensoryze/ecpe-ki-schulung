"""Figures and animations for notebook 02 (the weld seam dataset)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from scipy import ndimage

from .data import CLASS_NAMES, ROI, load_photo
from .display import show_gif
from .style import CLASS_COLORS, GOLD, GOLD_INK, GREY, NAVY, TZ, TZ_DIV, german, percent

SPLIT_NAMES = {"train": "Training", "val": "Validierung", "test": "Test"}
SPLIT_COLORS = {"train": NAVY, "val": GREY, "test": GOLD_INK}


# ---------------------------------------------------------------- single images

def show_part(row):
    """Camera image with the crop frame next to the cropped image of one row of the label table."""
    photo = load_photo(row["image"], crop=False)
    left, top, right, bottom = ROI
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1296 / 966, 1]})
    axes[0].imshow(photo, cmap="gray", vmin=0, vmax=255)
    axes[0].add_patch(Rectangle((left, top), right - left, bottom - top, fill=False, edgecolor=GOLD, lw=2.5))
    axes[0].set_title("Kamerabild mit Ausschnitt", color=NAVY)
    axes[1].imshow(photo[top:bottom, left:right], cmap="gray", vmin=0, vmax=255)
    label = row["label"] or "ohne Urteil"
    color = CLASS_COLORS[CLASS_NAMES.index(label)] if label in CLASS_NAMES else GREY
    axes[1].set_title(f"Teil {row['part']}: {label}", color=color)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_pixel(image, row, column, radius=4):
    """Mark one pixel and show the grey values around it."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].axhline(row, color=GOLD, lw=1)
    axes[0].axvline(column, color=GOLD, lw=1)
    axes[0].plot(column, row, "o", ms=11, mfc="none", mec=GOLD, mew=2.5)
    axes[0].set(xlabel="Spalte", ylabel="Zeile", title="Bild mit Markierung")
    rows = np.clip(np.arange(row - radius, row + radius + 1), 0, image.shape[0] - 1)
    columns = np.clip(np.arange(column - radius, column + radius + 1), 0, image.shape[1] - 1)
    patch = image[np.ix_(rows, columns)]
    axes[1].imshow(patch, cmap="gray", vmin=0, vmax=255)
    for i in range(len(rows)):
        for j in range(len(columns)):
            axes[1].text(j, i, patch[i, j], ha="center", va="center", fontsize=10,
                         color="black" if patch[i, j] > 130 else "white")
    axes[1].add_patch(Rectangle((radius - 0.5, radius - 0.5), 1, 1, fill=False, edgecolor=GOLD, lw=3))
    axes[1].set_title(f"Grauwert in der Mitte: {image[row, column]}")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- statistics

def plot_class_counts(counts):
    """Bars per split and class from a table with one row per split and one column per class."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(SPLIT_NAMES))
    for k, name in enumerate(CLASS_NAMES):
        values = [counts.loc[split, name] for split in SPLIT_NAMES]
        bars = ax.bar(x + (k - 0.5) * 0.38, values, width=0.36, color=CLASS_COLORS[k], label=name)
        ax.bar_label(bars, padding=2)
    ax.set_xticks(x, [f"{SPLIT_NAMES[s]} ({counts.loc[s].sum()})" for s in SPLIT_NAMES])
    ax.set(ylabel="Anzahl Bilder", title="Bilder je Menge und Klasse")
    ax.legend()
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.show()


def animate_mean(images, classes):
    """Animation: mean image per class over more and more images."""
    steps = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 200]
    chosen = [np.random.default_rng(c).permutation(np.where(classes == c)[0])[:steps[-1]] for c in range(2)]
    sums = [np.cumsum(images[index].astype(np.float32), axis=0) for index in chosen]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.5))
    pictures = []
    for c, ax in enumerate(axes):
        pictures.append(ax.imshow(np.zeros((128, 128)), cmap="gray", vmin=0, vmax=255))
        ax.set_title(CLASS_NAMES[c], color="black", fontsize=15)
        ax.axis("off")
    title = fig.suptitle("", color="black", fontweight="bold", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(k):
        n = steps[min(k, len(steps) - 1)]
        for c in range(2):
            pictures[c].set_data(sums[c][n - 1] / n)
        title.set_text(f"Mittelwert aus {n} Bildern je Klasse" if n > 1 else "Ein Bild je Klasse")

    show_gif(fig, update, frames=len(steps) + 1, interval=700, dpi=70, colors=96)


def plot_spread(std_ok, std_nok):
    """Standard deviation per pixel for both classes with a common colour bar."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    limit = max(std_ok.max(), std_nok.max())
    for c, (ax, image) in enumerate(zip(axes, [std_ok, std_nok])):
        picture = ax.imshow(image, cmap=TZ, vmin=0, vmax=limit)
        ax.set_title(f"Streuung {CLASS_NAMES[c]}", color=CLASS_COLORS[c])
        ax.axis("off")
    fig.colorbar(picture, ax=axes, label="Standardabweichung (Grauwerte)", shrink=0.85)
    plt.show()


def plot_difference(difference):
    """Difference of the two mean images: gold = NOK brighter, navy = OK brighter."""
    limit = np.abs(difference).max()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
    picture = ax.imshow(difference, cmap=TZ_DIV, vmin=-limit, vmax=limit)
    ax.set_title("Differenz NOK minus OK", color=NAVY)
    ax.axis("off")
    bar = fig.colorbar(picture, ax=ax, shrink=0.9)
    bar.set_label("OK heller                    NOK heller")
    plt.show()


def plot_histograms(images, classes):
    """Frequency of the grey values for both classes (logarithmic axis)."""
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for c, style in enumerate(["-", "--"]):
        counts = np.bincount(images[classes == c].ravel(), minlength=256)
        ax.plot(counts / counts.sum() * 100, color=CLASS_COLORS[c], lw=2, ls=style, label=CLASS_NAMES[c])
    ax.axvspan(250, 255, color=GOLD, alpha=0.5, lw=0)
    ax.annotate("übersteuert\n(ab 250)", (250, 1), (205, 1.2), color=GOLD_INK, ha="center",
                arrowprops={"arrowstyle": "->", "color": GOLD_INK})
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.1, 1, 10], ["0,01 %", "0,1 %", "1 %", "10 %"])
    ax.set(xlim=(0, 256), xlabel="Grauwert (0 = schwarz, 255 = weiß)", ylabel="Anteil der Pixel",
           title="Häufigkeit der Grauwerte je Klasse")
    ax.legend(loc="upper center", ncols=2)
    plt.tight_layout()
    plt.show()


def show_saturation(image, threshold=250):
    """Image next to a copy with all pixels at or above the threshold in gold."""
    mask = image >= threshold
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax in axes:
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.axis("off")
    axes[1].imshow(np.where(mask, 1.0, np.nan), cmap=ListedColormap([GOLD_INK]), interpolation="nearest")
    axes[0].set_title("Prüfbild", color=NAVY)
    axes[1].set_title(f"Grauwert ab {threshold}: {percent(mask.mean())}", color=GOLD_INK)
    plt.tight_layout()
    plt.show()


def plot_saturation_map(share, mean_image):
    """Share of images in which each pixel is saturated; the thin line is the outline of the mean seam."""
    fig, ax = plt.subplots(figsize=(6.6, 5), layout="constrained")
    picture = ax.imshow(share * 100, cmap=TZ, vmin=0, vmax=100)
    ax.contour(ndimage.gaussian_filter(mean_image, 2), levels=[88], colors=[GREY], linewidths=1.5)
    row, column = np.unravel_index(share.argmax(), share.shape)
    ax.annotate(f"{percent(share.max(), 0)} der Bilder", (column, row), (98, 12), color=NAVY, ha="center",
                fontweight="bold", arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.8})
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(True)
    ax.set_title("Übersteuerung je Pixel", color=NAVY)
    fig.colorbar(picture, ax=ax, label="Anteil der Bilder (%)", shrink=0.9)
    plt.show()


def plot_boxes(metrics, classes):
    """One pair of box plots per metric."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.1 * len(metrics), 4))
    for ax, (name, values) in zip(np.atleast_1d(axes), metrics.items()):
        boxes = ax.boxplot([values[classes == c] for c in range(2)], patch_artist=True, showfliers=False,
                           widths=0.55, medianprops={"color": NAVY, "linewidth": 2.5})
        for c, box in enumerate(boxes["boxes"]):
            box.set(facecolor=CLASS_COLORS[c], alpha=0.45, edgecolor=CLASS_COLORS[c])
            median = np.median(values[classes == c])
            ax.text(c + 1.32, median, german(median, 1), va="center", color=NAVY, fontsize=10)
        ax.set_xticks([1, 2], CLASS_NAMES)
        ax.set_xlim(0.5, 2.75)
        ax.set_title(name, color=NAVY)
    plt.tight_layout()
    plt.show()


def plot_scatter(x, y, classes, xlabel, ylabel):
    """Two metrics per image as a point cloud."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for c, marker in enumerate(["o", "^"]):
        ax.scatter(x[classes == c], y[classes == c], s=26, alpha=0.6, color=CLASS_COLORS[c], marker=marker,
                   lw=0, label=CLASS_NAMES[c])
    ax.set(xlabel=xlabel, ylabel=ylabel, title="Ein Punkt je Trainingsbild")
    ax.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- order and split

def plot_timeline(labels):
    """Class and split of every part over the part number."""
    rows = [("label", name, name, CLASS_COLORS[k]) for k, name in enumerate(CLASS_NAMES)]
    rows += [("split", key, name, SPLIT_COLORS[key]) for key, name in SPLIT_NAMES.items()]
    heights = [5.2, 4.2, 2.6, 1.6, 0.6]
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for (column, key, _, color), y in zip(rows, heights):
        ax.vlines(labels.loc[labels[column] == key, "part"], y - 0.4, y + 0.4, color=color, lw=1.1)
    ax.set_yticks(heights, [name for _, _, name, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Teilenummer", xlim=(labels["part"].min() - 6, labels["part"].max() + 6))
    ax.set_title("Urteil (oben) und Menge (unten) je Teil", color=NAVY)
    ax.spines["left"].set_visible(False)
    plt.tight_layout()
    plt.show()


def count_neighbors_in_training(parts, splits):
    """Number of test parts whose previous or next part is in the training set."""
    parts, splits = np.asarray(parts), np.asarray(splits)
    training = set(parts[splits == "train"])
    return sum(part - 1 in training or part + 1 in training for part in parts[splits == "test"])


# ---------------------------------------------------------------- disturbances

DISTURBANCES = ["Verschiebung", "Drehung", "Ungleiche Beleuchtung", "Unschärfe", "Rauschen", "Wenig Kontrast"]


def disturb(image, name, strength=1.0):
    """Image with one typical disturbance; strength runs from 0 (none) to 1 (full)."""
    image = np.asarray(image, dtype=float)
    height, width = image.shape
    if name == "Verschiebung":
        image = ndimage.shift(image, (-0.07 * height * strength, -0.13 * width * strength), order=1, mode="nearest")
    elif name == "Drehung":
        image = ndimage.rotate(image, 20 * strength, reshape=False, order=1, mode="nearest")
    elif name == "Ungleiche Beleuchtung":
        ramp = np.linspace(0, 1, width)
        image = image * (1 - 0.6 * strength * ramp) + 110 * strength * (1 - ramp)
    elif name == "Unschärfe":
        image = ndimage.gaussian_filter(image, 0.02 * width * strength)
    elif name == "Rauschen":
        image = image + 32 * strength * np.random.default_rng(1).normal(size=image.shape)
    elif name == "Wenig Kontrast":
        image = 100 + (image - 100) * (1 - 0.6 * strength)
    return np.clip(image, 0, 255)


def animate_disturbances(image):
    """Animation: the disturbances are added one after the other."""
    fig, ax = plt.subplots(figsize=(4.8, 5.2))
    picture = ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
    title = ax.set_title("Prüfbild", color="black", fontsize=15)
    fig.tight_layout()
    per_step, start = 3, 2
    last = start + per_step * len(DISTURBANCES) - 1

    def update(k):
        result = np.asarray(image, dtype=float)
        if k < start:
            title.set_text("Prüfbild")
        else:
            stage, part = divmod(min(k, last) - start, per_step)
            for name in DISTURBANCES[:stage]:
                result = disturb(result, name)
            result = disturb(result, DISTURBANCES[stage], (part + 1) / per_step)
            title.set_text(f"{stage + 1}. + {DISTURBANCES[stage]}")
        picture.set_data(result)

    show_gif(fig, update, frames=last + 4, interval=350, dpi=74, colors=56)
