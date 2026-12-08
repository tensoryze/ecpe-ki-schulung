"""Notebook 03: input tensors, training log, image changes and all figures for the convolutional network."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch import nn

from .data import CLASS_NAMES
from .display import show_gif
from .style import GOLD, GOLD_INK, GREEN, GREY, NAVY, RED, TZ, TZ_DIV, german, percent

MAP = "cividis"                                            # feature maps: dark blue = 0, yellow = strong response
PALE = "#E9ECF2"
CURVE_COLORS = [GREY, NAVY, GOLD_INK]


# ---------------------------------------------------------------- data and model

def to_inputs(images, device="cpu"):
    """Grey value images (N x H x W, 0 to 255) as network inputs (N x 1 x H x W, 0 to 1)."""
    return torch.tensor(np.asarray(images), dtype=torch.float32, device=device).unsqueeze(1) / 255


def count_weights(layer):
    """Number of learned values (weights and biases) of a layer or network."""
    return sum(p.numel() for p in layer.parameters())


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def probabilities(model, images):
    """Probability of OK and NOK for every grey value image."""
    model.eval()
    inputs = to_inputs(images, _device(model))
    return torch.cat([torch.softmax(model(part), dim=1) for part in inputs.split(64)]).cpu().numpy()


def _share_correct(model, images, y):
    return float(np.mean(probabilities(model, images).argmax(axis=1) == y))


@torch.no_grad()
def layer_table(model):
    """Output size and number of weights after every layer of TinyNet."""
    names = {nn.Conv2d: "Faltung", nn.BatchNorm2d: "Batch-Normalisierung", nn.MaxPool2d: "Max-Pooling",
             nn.AdaptiveAvgPool2d: "Mittelwert je Feature Map", nn.Linear: "Ausgang"}
    model.eval()
    x = torch.zeros(1, 1, 128, 128, device=_device(model))
    rows = [("Prüfbild", "1 × 128 × 128", "")]
    for k, part in enumerate(model, start=1):
        inner = list(part) if isinstance(part, nn.Sequential) else [part]
        for layer in inner:
            x = layer(x)
            if type(layer) not in names:
                continue
            shape = [n for n in x.shape[1:] if n > 1 or x.dim() == 2]
            weights = count_weights(layer)
            name = f"Block {k}: {names[type(layer)]}" if len(inner) > 1 else names[type(layer)]
            rows.append((name, " × ".join(map(str, shape)), german(weights) if weights else ""))
    rows.append(("Summe", "", german(count_weights(model))))
    return pd.DataFrame([row[1:] for row in rows], index=[row[0] for row in rows], columns=["Ausgabe", "Gewichte"])


# ---------------------------------------------------------------- small drawing helpers

def _clean(*axes):
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)


def _steps(image, levels=40):
    """Fewer grey levels, so that an animation keeps its colours."""
    return np.round(np.asarray(image, float) / 255 * (levels - 1)) / (levels - 1) * 255


def _grey(ax, image, title="", color=NAVY, size=12):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, color=color, fontsize=size)
    _clean(ax)


# ---------------------------------------------------------------- sections 2 and 3: convolution, pooling

def show_maps(image, maps, names):
    """Image and the feature maps of a convolution layer: dark = negative, gold = positive."""
    maps = maps.detach().cpu().squeeze(0).numpy()
    fig, axes = plt.subplots(1, 1 + len(maps), figsize=(3.3 * (1 + len(maps)), 3.6))
    _grey(axes[0], image, "Prüfbild")
    for ax, values, name in zip(axes[1:], maps, names):
        limit = np.abs(values).max() * 0.8
        ax.imshow(values, cmap=TZ_DIV, vmin=-limit, vmax=limit)
        ax.set_title(name, color=NAVY)
        _clean(ax)
    plt.tight_layout()
    plt.show()


def show_pooling(feature_map, steps=4):
    """The same feature map after repeated max pooling."""
    values = feature_map.detach().cpu().abs()[None]
    fig, axes = plt.subplots(1, steps + 1, figsize=(2.15 * (steps + 1), 2.6))
    for k, ax in enumerate(axes):
        ax.imshow(values[0], cmap=MAP)
        ax.set_title(f"{values.shape[-1]} × {values.shape[-1]}", color=NAVY)
        _clean(ax)
        values = nn.functional.max_pool2d(values, 2)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 5: receptive field

RECEPTIVE = [("Faltung 1", 3), ("Pooling 1", 4), ("Faltung 2", 8), ("Pooling 2", 10),
             ("Faltung 3", 18), ("Pooling 3", 22), ("Faltung 4", 38), ("Pooling 4", 46)]


def animate_receptive_field(photo):
    """Area of the input image that one value sees, layer by layer. Image is shown on a 128 pixel scale."""
    centre = 63.5
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(9.6, 4.5), gridspec_kw={"width_ratios": [1, 1.1]})
    ax.imshow(_steps(photo), cmap="gray", vmin=0, vmax=255, extent=(0, 128, 128, 0), interpolation="nearest")
    _clean(ax)
    area = plt.Rectangle((0, 0), 1, 1, fc=GOLD, alpha=0.25)
    edge = plt.Rectangle((0, 0), 1, 1, fill=False, ec=GOLD, lw=3)
    ax.add_patch(area)
    ax.add_patch(edge)
    title = ax.set_title(" ", color=NAVY)
    names, sizes = zip(*RECEPTIVE)
    shapes = bars.barh(range(8), sizes, color=PALE, height=0.72)
    texts = [bars.text(s + 1, k, f"{s} × {s}", va="center", color=GREY) for k, s in enumerate(sizes)]
    bars.set_yticks(range(8), names)
    bars.set(xlim=(0, 58), xlabel="Kantenlänge des rezeptiven Felds (Pixel)")
    bars.invert_yaxis()
    bars.tick_params(axis="y", length=0)
    plt.tight_layout()

    def update(frame):
        size = sizes[frame]
        for patch in (area, edge):
            patch.set_xy((centre - size / 2, centre - size / 2))
            patch.set_width(size)
            patch.set_height(size)
        title.set_text(f"Nach {names[frame]}: {size} × {size} Pixel")
        for k, (bar, text) in enumerate(zip(shapes, texts)):
            bar.set_color(GOLD_INK if k == frame else NAVY if k < frame else PALE)
            text.set_color(NAVY if k <= frame else GREY)

    show_gif(fig, update, frames=8, interval=800, dpi=90, colors=128)


# ---------------------------------------------------------------- section 6: training

class TrainingLog:
    """Records the loss of every step, the validation score of every epoch and the predictions for 24 fixed images."""

    def __init__(self, model, images, y):
        self.model, self.losses, self.scores, self.snapshots = model, [], [], []
        pick = np.random.default_rng(5).choice(len(images), 24, replace=False)
        self.images, self.y = images[pick], y[pick]
        self.base = 100 * np.mean(y)                       # prediction "always NOK"

    def batch(self, loss):
        self.losses.append(loss.item())
        step = len(self.losses)
        if step in (1, 8) or step % 16 == 0:
            training = self.model.training
            self.snapshots.append((step, probabilities(self.model, self.images)))
            self.model.train(training)

    def epoch(self, score):
        self.scores.append(score)
        n = len(self.scores)
        if n == 1 or n % 4 == 0:
            print(f"Epoche {n:2}:  Verlust {german(np.mean(self.losses[-16:]), 3)}   Trefferquote Validierung {percent(score)}")


def plot_training(log):
    """Learning curve: loss per step and validation score per epoch."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    steps_per_epoch = len(log.losses) / len(log.scores)
    epochs = np.arange(1, len(log.losses) + 1) / steps_per_epoch
    smooth = pd.Series(log.losses).rolling(16, min_periods=1).mean()
    a.plot(epochs, log.losses, color=GREY, lw=0.9, alpha=0.8, label="je Batch")
    a.plot(epochs, smooth, color=NAVY, lw=2.5, label="Mittel über 16 Batches")
    a.set(xlabel="Epoche", ylabel="Verlust", ylim=(0, None))
    a.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    a.set_title("Verlust im Training", color=NAVY)
    a.legend()
    n = np.arange(1, len(log.scores) + 1)
    b.plot(n, np.array(log.scores) * 100, "o-", color=GOLD_INK, lw=2.5, ms=5)
    b.axhline(log.base, color=GREY, ls="--", lw=1.2)
    b.text(n[-1], log.base - 2, "immer NOK", ha="right", va="top", color="#6B7584")
    b.set(xlabel="Epoche", ylabel="%", ylim=(30, 102))
    b.set_title("Trefferquote Validierung", color=NAVY)
    for ax in (a, b):
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.show()


def animate_training(log):
    """Predictions for 24 validation images while the network learns: green = correct, red = wrong."""
    fig, axes = plt.subplots(3, 8, figsize=(10.4, 5.2))
    titles = []
    for ax, image in zip(axes.flat, log.images):
        ax.imshow(_steps(image, 24), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(True)
        ax.spines[:].set_linewidth(4)
        titles.append(ax.set_title(" ", fontsize=11, pad=6))
    head = fig.suptitle(" ", color=NAVY, fontweight="bold")
    plt.tight_layout(h_pad=0.9, w_pad=0.5)

    def update(frame):
        step, p = log.snapshots[frame]
        predicted = p.argmax(axis=1)
        for ax, title, v, share, label in zip(axes.flat, titles, predicted, p.max(axis=1), log.y):
            color = GREEN if v == label else RED
            title.set_text(f"{CLASS_NAMES[v]} {percent(share, 0)}")
            title.set_color(color)
            ax.spines[:].set_color(color)
        head.set_text(f"Batch {step}: {int(np.sum(predicted == log.y))} von {len(predicted)} richtig")

    show_gif(fig, update, frames=len(log.snapshots), interval=500, dpi=80, colors=96)


# ---------------------------------------------------------------- section 7: predictions

def plot_confusion(cm):
    """Confusion matrix: rows = label, columns = prediction."""
    notes = [["richtig\nfreigegeben", "Pseudo-\nausschuss"], ["Schlupf", "richtig\naussortiert"]]
    fills = [["#E3F1E9", "#FBEBD3"], ["#F6DAD6", "#E3F1E9"]]
    inks = [[GREEN, GOLD_INK], [RED, GREEN]]
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for (i, j), v in np.ndenumerate(cm):
        ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=fills[i][j]))
        ax.text(j, i - 0.12, v, ha="center", va="center", fontsize=24, fontweight="bold", color=inks[i][j])
        ax.text(j, i + 0.25, notes[i][j], ha="center", va="center", fontsize=12, color="#333333")
    ax.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5), xlabel="Vorhersage des Netzes", ylabel="Annotation", aspect="equal")
    ax.set_xticks(range(2), CLASS_NAMES)
    ax.set_yticks(range(2), CLASS_NAMES)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{np.trace(cm)} von {cm.sum()} richtig", color=NAVY)
    plt.tight_layout()
    plt.show()


def show_errors(images, y, probs, most=8):
    """Wrong predictions, the most confident ones first."""
    predicted, sure = probs.argmax(axis=1), probs.max(axis=1)
    wrong = np.where(predicted != y)[0]
    wrong = wrong[np.argsort(-sure[wrong])][:most]
    cols = max(4, min(len(wrong), 5)) if len(wrong) <= 5 else 4
    rows = max(1, math.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.15 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        _grey(ax, images[i], f"Annotation {CLASS_NAMES[y[i]]}\nVorhersage {CLASS_NAMES[predicted[i]]}, {percent(sure[i], 0)}", RED, 11)
    plt.tight_layout()
    plt.show()


def plot_review(y, probs, limit):
    """Parts below the confidence limit go to manual inspection."""
    predicted, p = probs.argmax(axis=1), probs[:, 1]
    sure, right = probs.max(axis=1) >= limit, predicted == y
    height = np.random.default_rng(1).uniform(-0.5, 0.5, len(y))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axvspan(1 - limit, limit, color="#F4F0DA", lw=0)
    for mask, color, mark, name in ((right, GREEN, "o", "Vorhersage richtig"), (~right, RED, "X", "Vorhersage falsch")):
        ax.scatter(p[mask], height[mask], color=color, marker=mark, s=34 if mark == "o" else 90, alpha=0.65 if mark == "o" else 1,
                   edgecolor="white", linewidth=0.5, label=name, zorder=3 if mark == "o" else 4)
    ax.text(0.5, 0.82, "Nachprüfung", ha="center", va="center", color=GOLD_INK, fontweight="bold")
    ax.text(0.0, 0.82, "OK", ha="center", va="center", color=NAVY, fontweight="bold")
    ax.text(1.0, 0.82, "NOK", ha="center", va="center", color=NAVY, fontweight="bold")
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.65, 1.0), yticks=[], xlabel="Wahrscheinlichkeit für NOK")
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(lambda v, _: percent(v, 0))
    ax.set_title(f"Nachprüfung: {int(np.sum(~sure))} Teile     automatisch: {int(sure.sum())} Teile, davon falsch: {int(np.sum(sure & ~right))}",
                 color=NAVY)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 8: feature maps, kernels

@torch.no_grad()
def feature_maps(model, image):
    """Feature maps after convolution, normalization and ReLU of all four blocks."""
    model.eval()
    x, result = to_inputs(image[None], _device(model)), []
    for block in list(model)[:4]:
        x = block[:3](x)
        result.append(x[0].cpu().numpy())
        x = block[3](x)
    return result


def animate_maps(model, images, y, columns=8):
    """The most active feature maps of every block for several parts."""
    maps = [feature_maps(model, image) for image in images]
    fig = plt.figure(figsize=(10.8, 4.1))
    grid = fig.add_gridspec(4, columns + 4, left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.07, hspace=0.07,
                            width_ratios=[1, 1, 1, 1.05] + [1] * columns)
    left = fig.add_subplot(grid[:, :3])
    picture = left.imshow(_steps(images[0], 24), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    _clean(left)
    title = left.set_title(" ", pad=8)
    cells = []
    for r in range(4):
        picks = np.argsort(-np.mean([m[r].mean(axis=(1, 2)) for m in maps], axis=0))[:columns]
        limits = [max(np.quantile(m[r][p], 0.995) for m in maps) for p in picks]
        label = fig.add_subplot(grid[r, 3])
        label.axis("off")
        n = maps[0][r].shape[-1]
        label.text(0.95, 0.5, f"Block {r + 1}\n{n} × {n}", ha="right", va="center", fontsize=9.5, color=NAVY, transform=label.transAxes)
        for c, (p, limit) in enumerate(zip(picks, limits)):
            ax = fig.add_subplot(grid[r, 4 + c])
            cells.append((ax.imshow(maps[0][r][p], cmap=plt.get_cmap(MAP, 32), interpolation="nearest", vmin=0, vmax=max(limit, 1e-6)), r, p))
            _clean(ax)

    def update(frame):
        picture.set_data(_steps(images[frame], 24))
        title.set_text(f"{CLASS_NAMES[y[frame]]}-Naht")
        title.set_color(GREEN if y[frame] == 0 else RED)
        for im, r, p in cells:
            im.set_data(maps[frame][r][p])

    show_gif(fig, update, frames=len(images), interval=1100, dpi=90, colors=128)


@torch.no_grad()
def show_kernels(model, image, count=8):
    """Learned kernels of the first layer and their feature maps before ReLU: dark = negative, gold = positive."""
    model.eval()
    kernels = model[0][0].weight.cpu().numpy()[:, 0]
    maps = model[0][:2](to_inputs(image[None], _device(model)))[0].cpu().numpy()
    picks = np.argsort(-maps.std(axis=(1, 2)))[:count]
    fig, axes = plt.subplots(2, count, figsize=(10.8, 2.9))
    for column, k in zip(axes.T, picks):
        w, limit = kernels[k], np.abs(kernels[k]).max()
        column[0].imshow(w, cmap=TZ_DIV, vmin=-limit, vmax=limit)
        for (i, j), v in np.ndenumerate(w):
            column[0].text(j, i, german(v, 1).replace("-0,0", "0,0").replace("-", "−"), ha="center", va="center", fontsize=9.5,
                           color="white" if abs(v) > 0.6 * limit else NAVY)
        limit = np.quantile(np.abs(maps[k]), 0.98)
        column[1].imshow(maps[k], cmap=TZ_DIV, vmin=-limit, vmax=limit)
        _clean(*column)
    plt.tight_layout(h_pad=0.4, w_pad=0.4)
    plt.show()


# ---------------------------------------------------------------- section 9: robustness

def shift(images, pixels):
    """Move images to the right; the free border repeats the first column."""
    if pixels == 0:
        return images
    return np.concatenate([np.repeat(images[..., :1], pixels, axis=-1), images[..., :-pixels]], axis=-1)


def rotate(images, degrees):
    """Rotate images around their centre."""
    if degrees == 0:
        return images
    return ndimage.rotate(images, degrees, axes=(-1, -2), reshape=False, order=1, mode="nearest")


def change_light(images, factor):
    """Same parts, different lamp: multiply all grey values, clip at 255."""
    return np.clip(images.astype(np.float32) * factor, 0, 255).astype(np.uint8)


SHIFTS, ANGLES, LIGHTS = range(0, 41, 5), range(-60, 61, 15), [0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]


def plot_robustness(models, images, y):
    """Share of correct predictions for shifted, rotated, darker and brighter images: {name: model}."""
    tests = [("Verschiebung", "Pixel nach rechts", SHIFTS, shift, 1), ("Drehung", "Grad", ANGLES, rotate, 1),
             ("Licht", "% der normalen Helligkeit", LIGHTS, change_light, 100)]
    colors = CURVE_COLORS[-len(models):] if "MLP" not in models else CURVE_COLORS
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for ax, (title, label, values, change, scale) in zip(axes, tests):
        for (name, model), color in zip(models.items(), colors):
            scores = [100 * _share_correct(model, change(images, v), y) for v in values]
            ax.plot(np.array(values) * scale, scores, "o-", color=color, lw=2.5, ms=5, label=name)
        ax.axhline(100 * np.mean(y), color=GREY, ls="--", lw=1.2, label="immer NOK")
        ax.set(xlabel=label, ylim=(25, 102))
        ax.set_title(title, color=NAVY)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Trefferquote Test (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names))
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()


# ---------------------------------------------------------------- section 10: augmentation

def random_position(inputs, degrees=30, move=0.2, zoom=0.15):
    """Rotate, move, scale and mirror every image of the batch by a random amount."""
    n, device = len(inputs), inputs.device
    angle = (torch.rand(n, device=device) * 2 - 1) * math.radians(degrees)
    size = 1 + (torch.rand(n, device=device) * 2 - 1) * zoom
    mirror = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    dx, dy = (torch.rand(2, n, device=device) * 2 - 1) * move * 2          # grid runs from -1 to 1
    cos, sin = torch.cos(angle) / size, torch.sin(angle) / size
    matrix = torch.stack([torch.stack([cos * mirror, -sin, dx], 1), torch.stack([sin * mirror, cos, dy], 1)], 1)
    grid = nn.functional.affine_grid(matrix, inputs.shape, align_corners=False)
    return nn.functional.grid_sample(inputs, grid, align_corners=False, padding_mode="border")


def random_light(inputs, low=0.3, high=2.0):
    """Multiply the brightness of every image by a random factor."""
    share = torch.rand(len(inputs), 1, 1, 1, device=inputs.device)
    return (inputs * low * (high / low) ** share).clamp(0, 1)


def animate_variants(augment, images, frames=10):
    """The same eight training images as the network sees them in successive epochs."""
    inputs = to_inputs(images)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        variants = [inputs] + [augment(inputs) for _ in range(frames)]
    fig, axes = plt.subplots(1, len(images), figsize=(1.8 * len(images), 2.4))
    pictures = []
    for ax, image in zip(axes, images):
        pictures.append(ax.imshow(_steps(image), cmap="gray", vmin=0, vmax=255, interpolation="nearest"))
        _clean(ax)
    head = fig.suptitle(" ", color=NAVY, fontweight="bold")
    plt.tight_layout(w_pad=0.5)

    def update(frame):
        for picture, value in zip(pictures, variants[frame]):
            picture.set_data(_steps(value[0] * 255))
        head.set_text("Trainingsbilder" if frame == 0 else f"Epoche {frame}")

    show_gif(fig, update, frames=frames + 1, interval=600, dpi=80)
