"""Figures for notebook 00: pixels, colour channels, histograms, point operations and thresholds."""
import base64
import io

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from scipy import ndimage
from skimage.color import label2rgb

from .display import show_gif
from .style import GOLD, GOLD_INK, GREY, NAVY, TZ, compact, german, percent

HEIGHT_COLORS = ["#0A1A36", NAVY, "#8FA3C4", GOLD, "#F7F3D6"]   # low to high
EASE = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, 14))   # smooth movement for animations


def _gray(ax, image, title=None):
    """Draw a grey value image without axes."""
    _frame(ax)
    if title:
        ax.set_title(title, color=NAVY)
    return ax.imshow(image, cmap="gray", vmin=0, vmax=255)


def _frame(ax):
    """Remove the ticks but keep a thin frame, so that white images stay visible."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)


def _show_color(fig):
    """Show a figure with colour photos as JPEG."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpeg", dpi=90, pil_kwargs={"quality": 88})
    plt.close(fig)
    display({"image/jpeg": base64.b64encode(buffer.getvalue()).decode(), "text/plain": "Bild"},
            metadata=compact(fig, "image/jpeg"), raw=True)


def _histogram(ax, image, log=False):
    """Draw the histogram of a grey value image."""
    ax.hist(np.ravel(image), bins=64, range=(0, 256), color=NAVY)
    ax.set_xlim(0, 256)
    ax.set_xticks([0, 64, 128, 192, 255] if ax.get_window_extent().width > 220 else [0, 128, 255])
    ax.set_xlabel("Grauwert")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if log:
        ax.set_xlabel("Grauwert (Balkenhöhe logarithmisch)")
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_yticks([])


# ---------------------------------------------------------------- pixels

def show_numbers(images, titles=None, vmax=255):
    """Show small images with the number written into every pixel."""
    images = [images] if isinstance(images, np.ndarray) else images
    fig, axes = plt.subplots(1, len(images), figsize=(3.4 * len(images), 3.6), squeeze=False)
    for k, (ax, image) in enumerate(zip(axes.flat, images)):
        ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
        for (row, col), value in np.ndenumerate(image):
            ax.text(col, row, int(value), ha="center", va="center", color="black" if value > vmax / 2 else "white")
        ax.set_xticks(range(image.shape[1]))
        ax.set_yticks(range(image.shape[0]))
        ax.tick_params(length=0, colors=GREY)
        ax.set_xticks(np.arange(image.shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(image.shape[0] + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=GREY, lw=0.8)
        ax.tick_params(which="minor", length=0)
        if titles:
            ax.set_title(titles[k], color=NAVY)
    plt.tight_layout()
    plt.show()


def zoom_animation(image, row, col, size=7):
    """Zoom into a small window until the numbers of the pixels become visible."""
    height, width = image.shape
    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    fig.subplots_adjust(0.02, 0.02, 0.98, 0.92)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    grid = [ax.vlines(np.arange(width + 1) - 0.5, -0.5, height - 0.5, color=GOLD, lw=1, alpha=0),
            ax.hlines(np.arange(height + 1) - 0.5, -0.5, width - 0.5, color=GOLD, lw=1, alpha=0)]
    texts = [ax.text(c, r, image[r, c], ha="center", va="center", fontsize=14, fontweight="bold", alpha=0,
                     color="black" if image[r, c] > 127 else "white")
             for r in range(row, row + size) for c in range(col, col + size)]
    steps = np.concatenate([[0, 0, 0], EASE, np.ones(9)])

    def update(k):
        t = steps[k]
        ax.set_xlim((1 - t) * -0.5 + t * (col - 0.5), (1 - t) * (width - 0.5) + t * (col + size - 0.5))
        ax.set_ylim((1 - t) * (height - 0.5) + t * (row + size - 0.5), (1 - t) * -0.5 + t * (row - 0.5))
        for lines in grid:
            lines.set_alpha(np.clip((t - 0.3) / 0.5, 0, 1))
        for text in texts:
            text.set_alpha(float(k > 18))
        ax.set_title(f"{height} x {width} = {height * width} Pixel" if k <= 18 else "Jedes Pixel ist eine Zahl von 0 bis 255",
                     color=NAVY, fontsize=15)

    show_gif(fig, update, frames=len(steps), interval=200, colors=128)


def show_table(image):
    """Show the whole image as a table of numbers."""
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(image, cmap=TZ, vmin=0, vmax=255)
    for (row, col), value in np.ndenumerate(image):
        ax.text(col, row, value, ha="center", va="center", fontsize=8.5, color="white" if value > 127 else NAVY)
    ax.set_xticks(range(0, image.shape[1], 3))
    ax.set_yticks(range(0, image.shape[0], 3))
    ax.set_xlabel("Spalte")
    ax.set_ylabel("Zeile")
    ax.spines[["left", "bottom"]].set_visible(False)
    plt.show()


def show_crop(image, rows, cols):
    """Show an image with a frame and, next to it, the framed part. rows and cols are (start, stop)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    _gray(axes[0], image, f"Bild: {image.shape[0]} x {image.shape[1]} Pixel")
    axes[0].add_patch(Rectangle((cols[0], rows[0]), cols[1] - cols[0], rows[1] - rows[0], fill=False, ec=GOLD, lw=3))
    crop = image[rows[0]:rows[1], cols[0]:cols[1]]
    _gray(axes[1], crop, f"Ausschnitt: {crop.shape[0]} x {crop.shape[1]} Pixel")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- colour

def show_channels(color):
    """Show a colour image and its three channels."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7))
    axes[0, 0].imshow(color)
    axes[0, 0].set_title("Farbbild", color=NAVY)
    for k, name in enumerate(["Rot", "Grün", "Blau"]):
        only = np.zeros_like(color)
        only[..., k] = color[..., k]
        ax = axes.flat[k + 1]
        ax.imshow(only)
        ax.set_title(f"Kanal {k}: {name}", color=NAVY)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    _show_color(fig)


def show_gray_conversion(color, gray):
    """Show a colour image next to its grey value version."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    axes[0].imshow(color)
    axes[0].set_title("Farbbild: 3 Zahlen je Pixel", color=NAVY)
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Graustufen: 1 Zahl je Pixel", color=NAVY)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    _show_color(fig)


def channel_shift_animation(color):
    """Pull the red and the blue channel apart and push them together again."""
    small = color[::2, ::2]
    height, width = small.shape[:2]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    fig.subplots_adjust(0, 0, 1, 0.9)
    picture = ax.imshow(np.zeros((height + 60, width + 60, 3), np.uint8))
    ax.axis("off")
    shifts = np.concatenate([np.zeros(4), np.linspace(0, 30, 7), np.full(4, 30), np.linspace(30, 0, 7)]).astype(int)

    def update(k):
        frame = np.zeros((height + 60, width + 60, 3), np.uint8)
        for channel, shift in enumerate([-shifts[k], 0, shifts[k]]):
            top = left = 30 + shift
            frame[top:top + height, left:left + width, channel] = small[..., channel]
        picture.set_data(frame)
        ax.set_title("Kanäle deckungsgleich: Farbbild" if shifts[k] == 0 else f"Kanäle um {shifts[k]} Pixel verschoben",
                     color=NAVY, fontsize=15)

    show_gif(fig, update, frames=len(shifts), interval=180, colors=96)


def color_cube_animation(color, points=1500):
    """Show the pixels of a colour image as points in a turning cube with the axes red, green and blue."""
    pixels = color.reshape(-1, 3)
    pixels = pixels[np.random.default_rng(0).choice(len(pixels), points, replace=False)]
    fig = plt.figure(figsize=(7.4, 5.8))
    ax = fig.add_axes([0.02, 0.03, 0.88, 1.05], projection="3d")
    ax.plot([0, 255], [0, 255], [0, 255], color=GREY, ls="--", lw=2)
    ax.scatter(*pixels.T, c=pixels / 255, s=18, depthshade=False)
    ax.set(xlim=(0, 255), ylim=(0, 255), zlim=(0, 255))
    ax.set_xlabel("Rot", fontsize=14, labelpad=8)
    ax.set_ylabel("Grün", fontsize=14, labelpad=8)
    ax.set_zlabel("Blau", fontsize=14, labelpad=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_ticks([0, 128, 255])
        axis.set_tick_params(labelsize=12)
        axis.set_pane_color((1, 1, 1, 1))
    frames = 24

    def update(k):
        ax.view_init(elev=22, azim=-60 + 30 * np.sin(2 * np.pi * k / frames))

    show_gif(fig, update, frames=frames, interval=150, colors=128)


# ---------------------------------------------------------------- bit depth

def bit_depth_animation(image):
    """Reduce the number of grey levels step by step and show the histogram next to the image."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    picture = _gray(axes[0], image)
    fig.subplots_adjust(0.01, 0.14, 0.98, 0.9, wspace=0.08)

    def update(k):
        bits = 8 - k
        step = 256 // 2 ** bits
        coarse = image // step * step + step // 2 if step > 1 else image
        picture.set_data(coarse)
        values, counts = np.unique(coarse, return_counts=True)
        ax = axes[1]
        ax.clear()
        ax.bar(values, counts / counts.max(), width=2.5, color=NAVY)
        ax.set_xlim(-4, 260)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([0, 64, 128, 192, 255])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=14)
        ax.set_xlabel("Grauwert", fontsize=14)
        fig.suptitle(f"{bits} Bit: {2 ** bits} mögliche Graustufen", color=NAVY, fontweight="bold", fontsize=16)

    show_gif(fig, update, frames=8, interval=1200)


# ---------------------------------------------------------------- histogram and point operations

def plot_histogram(image, title=None):
    """Show an image and its histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.7]})
    _gray(axes[0], image, title)
    _histogram(axes[1], image)
    axes[1].axvline(np.mean(image), color=GOLD_INK, lw=2.5)
    axes[1].text(np.mean(image) + 4, axes[1].get_ylim()[1] * 0.92, f"Mittelwert {german(np.mean(image))}", color=GOLD_INK)
    axes[1].set_title("Histogramm", color=NAVY)
    plt.tight_layout()
    plt.show()


def compare_histograms(images, titles):
    """Show several images and their histograms below."""
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(min(3.6 * n, 11.5), 5.6 if n < 4 else 4.8), gridspec_kw={"height_ratios": [2.4, 1]}, squeeze=False)
    for k, image in enumerate(images):
        _gray(axes[0, k], image, titles[k])
        _histogram(axes[1, k], image)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- threshold and objects

def threshold_animation(image, otsu):
    """Move the threshold through the histogram and show the binary image."""
    thresholds = list(range(20, 80, 4)) + list(range(80, 250, 14))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.subplots_adjust(0.01, 0.16, 0.97, 0.87, wspace=0.06)
    _gray(axes[0], image).axes.set_title("Prüfbild", color=NAVY, fontsize=14)
    picture = axes[1].imshow(image > otsu, cmap="gray", vmin=0, vmax=1)
    _frame(axes[1])
    _histogram(axes[2], image, log=True)
    axes[2].tick_params(labelsize=13)
    axes[2].xaxis.label.set_size(13)
    low, high = axes[2].get_ylim()
    axes[2].set_ylim(low, high * 4)
    axes[2].axvline(otsu, color=GREY, ls="--", lw=2)
    axes[2].text(otsu + 4, high * 1.5, f"Otsu: {otsu}", color="#5F6B7C", fontsize=13)
    axes[2].set_title("Histogramm mit Schwellwert", color=NAVY, fontsize=14)
    line = axes[2].axvline(otsu, color=GOLD_INK, lw=4)

    def update(k):
        binary = image > thresholds[k]
        picture.set_data(binary)
        line.set_xdata([thresholds[k]] * 2)
        axes[1].set_title(f"Schwellwert {thresholds[k]}: {percent(binary.mean(), 0)} weiß", color=NAVY, fontsize=14)

    show_gif(fig, update, frames=len(thresholds), interval=250, colors=128)


def show_threshold(image, threshold):
    """Show the image, its histogram with the threshold and the binary image."""
    binary = image > threshold
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    _gray(axes[0], image, "Bild")
    _histogram(axes[1], image, log=True)
    axes[1].axvline(threshold, color=GOLD_INK, lw=3)
    axes[1].set_title(f"Schwellwert {threshold}", color=NAVY)
    axes[2].imshow(binary, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Binärbild: {percent(binary.mean())} weiß", color=NAVY)
    _frame(axes[2])
    plt.tight_layout()
    plt.show()


def remove_small(binary, min_size):
    """Remove connected white areas with fewer than min_size pixels."""
    labels, _ = ndimage.label(binary)
    keep = np.bincount(labels.ravel()) >= min_size
    keep[0] = False                                   # label 0 is the background
    return keep[labels]


def show_objects(image, labels, title):
    """Colour every numbered object of an image."""
    colors = [to_rgb(c) for c in (NAVY, GOLD, "#8FA3C4", GOLD_INK, "#5C7FB8", "#E6DFB0")]
    overlay = label2rgb(labels, image=image, bg_label=0, alpha=0.6, colors=colors)
    fig, ax = plt.subplots(figsize=(7.2, 5.9))
    ax.imshow(overlay)
    for k, (row, col) in enumerate(ndimage.center_of_mass(labels > 0, labels, range(1, labels.max() + 1)), start=1):
        ax.text(col, row, k, ha="center", va="center", fontsize=11, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0A1A36", ec="none"))
    ax.set_title(title, color=NAVY)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- height map

def plot_profile(image, row):
    """Show the grey values along one image row."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.9]})
    _gray(axes[0], image, "Prüfbild").axes.axhline(row, color=GOLD, lw=2.5)
    axes[1].fill_between(np.arange(image.shape[1]), image[row], color="#C9D2E0")
    axes[1].plot(image[row], color=NAVY, lw=1.5)
    axes[1].set_xlim(0, image.shape[1] - 1)
    axes[1].set_ylim(0, 260)
    axes[1].set_xlabel("Spalte")
    axes[1].set_ylabel("Grauwert")
    axes[1].set_title(f"Grauwerte in Zeile {row}", color=NAVY)
    plt.tight_layout()
    plt.show()


def show_height_maps(images, titles, step=6):
    """Show images as landscapes: the grey value is the height."""
    colors = LinearSegmentedColormap.from_list("height", HEIGHT_COLORS)
    fig = plt.figure(figsize=(5.8 * len(images), 5))
    for k, image in enumerate(images):
        z = image[::step, ::step].astype(float)
        rows, cols = np.mgrid[0:z.shape[0], 0:z.shape[1]] * step
        ax = fig.add_subplot(1, len(images), k + 1, projection="3d")
        ax.plot_surface(cols, rows, z, cmap=colors, rstride=1, cstride=1, linewidth=0, antialiased=False)
        ax.invert_yaxis()
        ax.view_init(elev=48, azim=-70)
        ax.set_box_aspect((1, 1, 0.45))
        ax.set_xlabel("Spalte", labelpad=10)
        ax.set_ylabel("Zeile", labelpad=10)
        ax.set_xticks([0, 200, 400])
        ax.set_yticks([0, 200, 400])
        ax.set_zticks([0, 128, 255])
        ax.set_title(titles[k], color=NAVY, y=0.98)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 1))
    fig.subplots_adjust(0, 0.02, 0.97, 0.97, wspace=0.05)
    plt.show()


def turn_height_map(image, title, step=6):
    """Show one image as a landscape that can be turned with the mouse."""
    import plotly.graph_objects as go
    z = image[::step, ::step]
    scale = [[k / 4, color] for k, color in enumerate(HEIGHT_COLORS)]
    cols, rows = list(range(0, image.shape[1], step)), list(range(0, image.shape[0], step))
    fig = go.Figure(go.Surface(x=cols, y=rows, z=z.astype(int).tolist(), colorscale=scale, showscale=False))
    fig.update_layout(title=title, height=480, margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(xaxis_title="Spalte", yaxis_title="Zeile", zaxis_title="Grauwert",
                                 yaxis_autorange="reversed", aspectratio=dict(x=1, y=1, z=0.45),
                                 camera_eye=dict(x=-0.4, y=-1.5, z=1.1)))
    fig.show(renderer="colab")
