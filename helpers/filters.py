"""Figures, animations and test images for notebook 01 (filters)."""
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb

from .data import load_photo
from .display import show_gif
from .style import GOLD, GOLD_INK, GREEN, GREY, NAVY, RED, TZ, TZ_DIV, german

PRESETS = {
    "Original": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "Mittelwert": [[1 / 9] * 3] * 3,
    "Schärfen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "Schärfen extrem": [[-2, -2, -2], [-2, 17, -2], [-2, -2, -2]],
    "Sobel x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Sobel y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "Laplace": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "Prägung": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


# ---------------------------------------------------------------- small drawing helpers

def _number(value):
    """Short German number: 0.111 -> 0,11 and 3.0 -> 3."""
    return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",").replace("-0,", "−0,").replace("-", "−") or "0"


def _frame(ax):
    """No ticks, thin grey frame on all sides."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(GREY)


def _grid(ax, values, title="", cmap="gray", vmin=0, vmax=255, size=12, skip_zero=False):
    """A small table of numbers drawn as coloured cells. Returns the image and the text objects."""
    values = np.asarray(values, float)
    picture = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    texts = {}
    for (i, j), v in np.ndenumerate(values):
        red, green, blue, _ = picture.cmap(picture.norm(v))
        dark = 0.3 * red + 0.6 * green + 0.1 * blue < 0.55
        label = "" if skip_zero and v == 0 else _number(v)
        texts[i, j] = ax.text(j, i, label, ha="center", va="center", fontsize=size, fontweight="bold",
                              color="white" if dark else NAVY)
    n_rows, n_cols = values.shape
    ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="both", length=0)
    _frame(ax)
    ax.set_title(title, color=NAVY)
    return picture, texts


def _photo(ax, image, title="", color=NAVY, signed=False, border=None, **limits):
    """One grey value image. signed=True: mid grey means 0, white positive, black negative."""
    if signed:
        top = np.percentile(np.abs(image), 99) or 1
        limits = {"vmin": -top, "vmax": top}
    smooth = "bilinear" if len(image) > 100 else "nearest"
    ax.imshow(image, cmap="gray", interpolation=smooth, **(limits or {"vmin": 0, "vmax": 255}))
    ax.set_title(title, color=color)
    _frame(ax)
    for spine in ax.spines.values():
        spine.set_visible(border is not None)
        spine.set_color(border or GREY)
        spine.set_linewidth(5)


# ---------------------------------------------------------------- sections 1 to 4: kernels

def plot_window(image, row, col):
    """An image with a 3 x 3 frame and the nine grey values below the frame."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    _photo(axes[0], image, f"Pixel in Zeile {row}, Spalte {col}")
    axes[0].add_patch(plt.Rectangle((col - 1.5, row - 1.5), 3, 3, fill=False, ec=GOLD, lw=3))
    _grid(axes[1], image[row - 1:row + 2, col - 1:col + 2], "Das Fenster als Zahlen", size=20)
    axes[1].add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=GOLD, lw=4))
    plt.tight_layout()
    plt.show()


def animate_correlation(pixels, kernel):
    """Animation: the window moves over the pixels and fills the result table."""
    n = len(pixels) - 2
    total = np.array([[(pixels[i:i + 3, j:j + 3] * kernel).sum() for j in range(n)] for i in range(n)])
    top = np.abs(total).max()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.3), gridspec_kw={"width_ratios": [7, 3, 5]})
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.15, wspace=0.08)
    _grid(axes[0], pixels, "Bild (7 × 7)", vmax=26, size=14)
    _grid(axes[1], kernel, "Filterkern (3 × 3)", cmap=TZ_DIV, vmin=-3.5, vmax=3.5, size=16)
    picture, texts = _grid(axes[2], np.zeros((n, n)), "Ergebnis (5 × 5)", cmap=TZ_DIV, vmin=-1.3 * top, vmax=1.3 * top, size=14)
    for text in texts.values():
        text.set_text("")
    window = axes[0].add_patch(plt.Rectangle((-0.5, -0.5), 3, 3, fill=False, ec=GOLD, lw=5, zorder=5))
    cursor = axes[2].add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec=GOLD, lw=5, zorder=5))
    formula = fig.text(0.5, 0.045, "", ha="center", fontsize=16, color=NAVY)
    shown = np.zeros((n, n))

    def update(k):
        if k >= n * n:
            return                                   # last frames: hold the finished result
        i, j = divmod(k, n)
        window.set_xy((j - 0.5, i - 0.5))
        cursor.set_xy((j - 0.5, i - 0.5))
        shown[i, j] = total[i, j]
        picture.set_data(shown)
        texts[i, j].set_text(_number(total[i, j]))
        texts[i, j].set_color("white" if abs(total[i, j]) > 0.75 * top else NAVY)
        terms = [f"{'−' if kernel[a, b] < 0 else '+'} {_number(abs(kernel[a, b]))}·{pixels[i + a, j + b]:.0f}"
                 for a in range(3) for b in range(3) if kernel[a, b]]
        formula.set_text(" ".join(terms).removeprefix("+ ") + f"  =  {_number(total[i, j])}")

    show_gif(fig, update, frames=n * n + 5, interval=550)


def timed(function, *inputs):
    """Run a function. Returns the result and the time in milliseconds."""
    start = time.perf_counter()
    result = function(*inputs)
    return result, 1000 * (time.perf_counter() - start)


def show_filter(image, kernel, result, title="Ergebnis"):
    """Original, kernel with its weights and the filtered image. Sum of weights 0: mid grey means 0."""
    kernel = np.asarray(kernel, float)
    signed = abs(kernel.sum()) < 1e-6
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 0.55, 1]})
    _photo(axes[0], image, "Original")
    if kernel.size <= 25:
        top = max(np.abs(kernel).max(), 1e-6) * 1.4
        _grid(axes[1], kernel, f"Summe der Gewichte: {_number(round(kernel.sum(), 6))}", cmap=TZ_DIV, vmin=-top, vmax=top,
              size=14 if len(kernel) == 3 else 9)
    else:
        axes[1].imshow(kernel, cmap=TZ, vmin=0)
        axes[1].set_title(f"Filterkern {len(kernel)} × {len(kernel)}", color=NAVY)
        _frame(axes[1])
    _photo(axes[2], result, title, signed=signed)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 5: smoothing and repairing

def plot_kernel_3d(kernel):
    """Weights of a kernel as numbers and as a 3D surface."""
    fig = plt.figure(figsize=(11, 4.3))
    left = fig.add_subplot(1, 2, 1)
    _grid(left, kernel * 100, "Gewichte in Prozent", cmap=TZ, vmin=0, vmax=100 * kernel.max(), size=10)
    right = fig.add_subplot(1, 2, 2, projection="3d")
    y, x = np.mgrid[:len(kernel), :len(kernel)] - len(kernel) // 2
    right.plot_surface(x, y, kernel * 100, cmap=TZ, edgecolor=NAVY, linewidth=0.4, vmin=-1)
    right.set_title("Dieselben Gewichte als Höhe", color=NAVY)
    right.set_xlabel("Spalte")
    right.set_ylabel("Zeile")
    right.view_init(28, -55)
    plt.tight_layout()
    plt.show()


def animate_gauss(image):
    """Animation: growing sigma, bell curve on the left, smoothed image on the right."""
    sigmas = np.geomspace(0.3, 14, 14)
    x = np.linspace(-30, 30, 301)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.13, wspace=0.08)
    line, = axes[0].plot(x, x * 0, color=NAVY, lw=3)
    axes[0].set(xlim=(-30, 30), ylim=(0, 1.08), xlabel="Abstand vom mittleren Pixel", yticks=[])
    axes[0].spines["left"].set_visible(False)
    title = axes[0].set_title("", color=NAVY, fontsize=14)
    picture = axes[1].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Bild nach dem Filter", color=NAVY, fontsize=14)
    axes[1].axis("off")

    def update(k):
        sigma = sigmas[min(k, len(sigmas) - 1)]
        line.set_ydata(np.exp(-x ** 2 / (2 * sigma ** 2)))
        title.set_text(f"Glocke mit Sigma = {german(sigma, 1)} Pixel")
        picture.set_data(cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma))

    show_gif(fig, update, frames=len(sigmas) + 4, interval=500)


def add_defective_pixels(image, share, seed=0):
    """Set a share of all pixels to black or white."""
    random = np.random.default_rng(seed).random(image.shape)
    damaged = image.copy()
    damaged[random < share / 2] = 0
    damaged[random > 1 - share / 2] = 255
    return damaged


def add_noise(image, strength, seed=0):
    """Random deviation for every pixel."""
    return (image + np.random.default_rng(seed).normal(0, strength, image.shape)).astype(np.float32)


def add_stripes(image, waves_x=12, waves_y=5, strength=90):
    """Add diagonal stripes: number of waves across the image width and height."""
    rows, cols = np.mgrid[:image.shape[0], :image.shape[1]]
    phase = cols * waves_x / image.shape[1] + rows * waves_y / image.shape[0]
    return (image + strength * np.sin(2 * np.pi * phase)).astype(np.float32)


def light_from_right(image, strength=165):
    """Stray light that becomes stronger to the right."""
    cols = np.arange(image.shape[1]) / image.shape[1]
    return np.tile(strength * cols ** 1.5, (image.shape[0], 1)).astype(np.float32)


def compare_repairs(original, images, titles):
    """Damaged, wrongly repaired and well repaired image with the mean deviation from the original."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.9))
    for ax, image, title, color in zip(axes, images, titles, [RED, GREY, GREEN]):
        deviation = np.abs(np.asarray(image, float) - original).mean()
        _photo(ax, image, f"{title}\nAbweichung {german(deviation, 1)}", color="#5F6B7C" if color == GREY else color, border=color)
    _photo(axes[3], original, "Original\nAbweichung 0", border=NAVY)
    plt.tight_layout()
    plt.show()


def plot_spectrum(striped, spectrum, cleaned, repaired):
    """Striped image, its spectrum, the spectrum without the two points and the repaired image."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.7))
    middle = len(striped) // 2
    zoom = slice(middle - 30, middle + 31)
    _photo(axes[0], striped, "Bild mit Streifen")
    for ax, values, title in [(axes[1], spectrum, "Spektrum"), (axes[2], cleaned, "Punkte gelöscht")]:
        ax.imshow(np.log1p(np.abs(values))[zoom, zoom], cmap=TZ, extent=(-30.5, 30.5, 30.5, -30.5),
                  vmin=8, vmax=np.log1p(np.abs(spectrum)).max())
        for sign in (-1, 1):
            ax.add_patch(plt.Circle((sign * 12, sign * 5), 4, fill=False, ec=GOLD_INK, lw=3))
        ax.set_title(title, color=NAVY)
        _frame(ax)
    _photo(axes[3], repaired, "Zurückgerechnetes Bild")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 6: edges

def plot_profile(image, row, change):
    """One image row as a curve and the difference between neighbouring pixels."""
    fig = plt.figure(figsize=(12, 4.6))
    left = fig.add_subplot(1, 2, 1)
    _photo(left, image, f"Bildzeile {row}")
    left.axhline(row, color=GOLD, lw=2.5)
    axes = [fig.add_subplot(2, 2, 2), fig.add_subplot(2, 2, 4)]
    axes[0].plot(image[row], color=NAVY)
    axes[0].set_title("Grauwerte der Zeile", color=NAVY)
    axes[1].plot(np.arange(len(change)) + 0.5, change, color=GOLD_INK)
    axes[1].axhline(0, color=GREY, lw=1)
    axes[1].set_title("Unterschied zum rechten Nachbarn", color=NAVY)
    axes[1].set_xlabel("Spalte")
    for ax in axes:
        ax.set_xlim(0, image.shape[1])
        ax.margins(y=0.1)
    plt.tight_layout()
    plt.show()


def plot_gradient(gx, gy, magnitude):
    """Sobel x, Sobel y (mid grey = 0) and the edge strength."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    _photo(axes[0], gx, "Sobel x: senkrechte Kanten", signed=True)
    _photo(axes[1], gy, "Sobel y: waagrechte Kanten", signed=True)
    _photo(axes[2], magnitude, "Kantenstärke", vmin=0, vmax=np.percentile(magnitude, 99))
    plt.tight_layout()
    plt.show()


def _direction_colors(angle, strength):
    """Direction (in radians) as colour, strength (0 to 1) as brightness."""
    hue = (angle + np.pi) / (2 * np.pi)
    return hsv_to_rgb(np.stack([hue, np.full_like(hue, 0.85), strength], -1))


def plot_direction(angle, magnitude):
    """Direction of the gradient as colour with a colour wheel as legend."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].imshow(_direction_colors(angle, np.clip(magnitude / np.percentile(magnitude, 98), 0, 1)))
    axes[0].set_title("Farbe: Richtung, Helligkeit: Kantenstärke", color=NAVY)
    axes[0].axis("off")
    y, x = np.mgrid[-1.0:1:300j, -1.0:1:300j]
    radius = np.hypot(x, y)
    wheel = np.ones((300, 300, 3))
    ring = (radius < 0.98) & (radius > 0.45)
    wheel[ring] = _direction_colors(np.arctan2(y, x), np.full_like(x, 0.95))[ring]
    axes[1].imshow(wheel, extent=(-1, 1, 1, -1))
    for dx, dy, text in [(1, 0, "0°"), (0, 1, "90°"), (-1, 0, "180°"), (0, -1, "−90°")]:
        axes[1].text(1.2 * dx, 1.16 * dy, text, ha="center", va="center", fontsize=12, color=NAVY)
        axes[1].annotate("", xy=(0.4 * dx, 0.4 * dy), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.5})
    axes[1].set(xlim=(-1.45, 1.45), ylim=(1.35, -1.35))
    axes[1].set_title("Wird heller in Richtung", color=NAVY)
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def show_edges(edge_images, titles):
    """Binary edge images with the share of edge pixels."""
    fig, axes = plt.subplots(1, len(edge_images), figsize=(12.5, 3.8))
    for ax, edges, title in zip(axes, edge_images, titles):
        _photo(ax, edges, f"{title}\n{german(np.count_nonzero(edges))} Kantenpixel", vmin=0, vmax=1)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 8: correlation and convolution

def show_tables(tables, titles):
    """Small number tables side by side."""
    fig, axes = plt.subplots(1, len(tables), figsize=(3.1 * len(tables), 3.5))
    for ax, table, title in zip(axes, tables, titles):
        _grid(ax, table, title, cmap=TZ, vmin=0, vmax=np.max(table), size=13, skip_zero=True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 9: template matching

def make_search_sheet(images, rows=5, cols=8, target=25, seed=7):
    """Put many seams on one sheet. Returns the sheet, the wanted seam and its true position (row, col)."""
    random = np.random.default_rng(seed)
    cell, size = images.shape[1] + 8, images.shape[1]
    sheet = np.zeros((rows * cell, cols * cell), np.float32)
    for k, number in enumerate(random.choice(len(images), rows * cols, replace=False)):
        row, col = np.array(divmod(k, cols)) * cell + random.integers(0, 8, 2)
        sheet[row:row + size, col:col + size] = images[number]
        if k == target:
            template, position = images[number].astype(np.float32), (int(row), int(col))
    return sheet, template, position


def plot_match(sheet, dark_sheet, template, score):
    """Dark sheet, score map and the place of the highest score."""
    row, col = np.unravel_index(score.argmax(), score.shape)
    height, width = template.shape
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    _photo(axes[0, 0], dark_sheet, "Suchbild: 15 % Licht und starkes Rauschen")
    axes[0, 1].imshow(score, cmap=TZ, vmin=0.4 * score.max(), vmax=score.max(), extent=(0, score.shape[1], score.shape[0], 0))
    axes[0, 1].plot(col, row, "o", mfc="none", mec=GREEN, ms=26, mew=4)
    axes[0, 1].set_title(f"Trefferkarte, höchster Wert {german(score.max(), 2)}", color=NAVY)
    _frame(axes[0, 1])
    _photo(axes[1, 0], sheet, "Dieselbe Fläche gut beleuchtet, Fundstelle grün")
    axes[1, 0].add_patch(plt.Rectangle((col, row), width, height, fill=False, ec=GREEN, lw=5))
    found = [template, dark_sheet[row:row + height, col:col + width], sheet[row:row + height, col:col + width]]
    axes[1, 1].axis("off")
    for k, (image, title) in enumerate(zip(found, ["Vorlage", "Fundstelle\nim Suchbild", "Fundstelle\nbeleuchtet"])):
        _photo(axes[1, 1].inset_axes([0.02 + 0.335 * k, 0.2, 0.3, 0.5]), image, title)
    plt.tight_layout()
    plt.show()


def make_variants(seam):
    """The same seam with changed light, rotation, size and cover."""
    size = len(seam)

    def warp(angle=0, scale=1.0):
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
        return cv2.warpAffine(seam, matrix, (size, size), borderValue=45)

    covered = seam.copy()
    covered[size // 2:] = 20
    return {"Original": seam, "10 % Licht": seam * 0.1, "mit Rauschen": add_noise(seam, 40), "30° gedreht": warp(30),
            "90° gedreht": warp(90), "60 % Größe": warp(scale=0.6), "Kontrast umgekehrt": 255 - seam, "halb verdeckt": covered}


def plot_scores(variants, scores):
    """Variants of one seam with their best score; green above 0.8."""
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7))
    for ax, name in zip(axes.flat, variants):
        color = GREEN if scores[name] > 0.8 else RED
        _photo(ax, variants[name], f"{name}\n{german(scores[name], 2)}", color=color, border=color)
    plt.tight_layout(h_pad=2)
    plt.show()


# ---------------------------------------------------------------- section 10: morphology

def make_dirty_mask(seed=3):
    """Binary image of a seam (0 or 255), clean and with added dots, holes and vertical cracks."""
    smooth = cv2.GaussianBlur(load_photo("bilder/1114.webp", 400), (0, 0), 5)
    _, regions = cv2.connectedComponents(np.uint8(smooth > 40))
    clean = np.uint8(regions == regions[220, 200]) * 255
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    clean = cv2.drawContours(np.zeros_like(clean), contours, -1, 255, -1)
    random = np.random.default_rng(seed)
    dirty = clean.copy()
    dirty[random.random(clean.shape) < 0.03] = 255
    dirty[random.random(clean.shape) < 0.03] = 0
    for col in range(120, 320, 45):
        dirty[:, col:col + 5] = 0
    return clean, dirty


def count_objects(mask):
    """Number of connected white regions."""
    return cv2.connectedComponents(mask)[0] - 1


def show_masks(masks, titles):
    """Binary images with the number of white objects."""
    fig, axes = plt.subplots(1, len(masks), figsize=(12.4, 12.4 / len(masks) + 0.3))
    for ax, mask, title in zip(axes, masks, titles):
        n = count_objects(mask)
        _photo(ax, mask, f"{title}\n{german(n)} {'Objekt' if n == 1 else 'Objekte'}")
    plt.tight_layout()
    plt.show()
