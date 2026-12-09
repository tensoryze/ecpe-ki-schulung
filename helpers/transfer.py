"""Notebook 03: deep networks, transfer learning, explanations of a prediction and all figures."""
import base64
import io
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from PIL import Image

from .data import CLASS_NAMES
from .display import show_gif
from .style import DPI, GOLD_INK, GREEN, GREY, NAVY, RED, german, percent

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SQUARE = (slice(4, 20), slice(4, 20))              # marker in the top left corner


# ---------------------------------------------------------------- data and layers

def to_tensor(images):
    """Grey value images (N x H x W, 0 to 255) as a tensor N x 1 x H x W with values 0 to 1."""
    return torch.tensor(np.asarray(images), dtype=torch.float32).unsqueeze(1) / 255


class ImageNetInput(nn.Module):
    """Turns grey images into the three standardised colour channels a pretrained network expects."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class Augment(nn.Module):
    """Random rotation, shift, scale, mirror and brightness; active only during training."""

    def __init__(self, degrees=15, shift=0.1, scale=0.1, light=(0.6, 1.5)):
        super().__init__()
        self.degrees, self.shift, self.scale, self.light = degrees, shift, scale, light

    def forward(self, x):
        if not self.training:
            return x
        n = len(x)

        def rand(low, high):
            return torch.empty(n, device=x.device).uniform_(low, high)

        angle = rand(-self.degrees, self.degrees) * math.pi / 180
        scale = rand(1 - self.scale, 1 + self.scale)
        mirror = torch.where(rand(0, 1) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
        dx, dy = rand(-2 * self.shift, 2 * self.shift), rand(-2 * self.shift, 2 * self.shift)
        theta = torch.stack([torch.stack([cos * mirror, -sin, dx], 1), torch.stack([sin * mirror, cos, dy], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        out = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        gain = torch.exp(rand(math.log(self.light[0]), math.log(self.light[1])))
        return (out * gain.view(-1, 1, 1, 1)).clamp(0, 1)


def count(model, trainable=False):
    """Number of parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable)


def batches(images, epochs, optimizer, size=32):
    """Positions of 32 random images at a time; the learning rate rises first and falls towards the end."""
    full = len(images) // size * size                  # leave out the last incomplete batch
    steps = epochs * full // size
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, [group["lr"] for group in optimizer.param_groups], total_steps=steps)
    for _ in range(epochs):
        for batch in torch.randperm(len(images))[:full].split(size):
            yield batch
            plan.step()


def run(model, images, batch=64):
    """Output of a model for many images, without training."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(part) for part in images.split(batch)])


def probability(model, images):
    """Probability for NOK of every image."""
    return run(model, images).softmax(1)[:, 1].cpu().numpy()


def accuracy(model, images, labels):
    """Share of correct predictions."""
    return float((run(model, images).argmax(1) == labels).float().mean())


# ---------------------------------------------------------------- small drawing helpers

def _predicted(p):
    return (np.asarray(p) >= 0.5).astype(int)


def _sure(p):
    """Confidence of a prediction as text."""
    return percent(max(p, 1 - p), 0)


def _grey(ax, image, title="", color=NAVY, size=None):
    image = image.detach().cpu().squeeze().numpy() if torch.is_tensor(image) else image
    high = 255 if image.max() > 1.5 else 1
    ax.imshow(image, cmap="gray", vmin=0, vmax=high)
    ax.set_title(title, color=color, fontsize=size)
    ax.axis("off")


def _heat(ax, image, heat, title="", color=NAVY, size=None):
    _grey(ax, image, title, color, size)
    h = image.shape[-1]
    ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1, extent=(-0.5, h - 0.5, h - 0.5, -0.5), interpolation="bicubic")


def _frame(ax, color, lw=4):
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=color, lw=lw, clip_on=False))


def _show_photo(fig):
    """Show a figure with many photos as JPEG (small file, true colours)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="jpg", dpi=90, bbox_inches="tight", pil_kwargs={"quality": 90, "subsampling": 0})
    plt.close(fig)
    display({"image/jpeg": base64.b64encode(buffer.getvalue()).decode(), "text/plain": "Figure"},
            metadata={"image/jpeg": {"width": int(Image.open(buffer).width * DPI / 90)}}, raw=True)


# ---------------------------------------------------------------- sections 1 and 2: deep networks

def small(images):
    """Images shrunk from 128 x 128 to 32 x 32 pixels and standardised."""
    return (F.avg_pool2d(images, 4) - 0.25) / 0.22


def gradient_sizes(model):
    """Size of the gradient in every convolution layer, from the input to the output."""
    return [m.weight.grad.norm().item() for m in model.modules() if isinstance(m, nn.Conv2d)]


def _power(v, _=None):
    n = int(round(math.log10(v)))
    return "1" if n == 0 else f"$10^{{{n}}}$"


def plot_gradients(curves):
    """Size of the gradient over the layer number, one curve per network."""
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for (name, values), color in zip(curves.items(), [GREY, NAVY]):
        ax.semilogy(range(1, len(values) + 1), values, "o-", color=color, lw=2.5)
        low = values[0] < 1e-5
        ax.text(len(values) / 2 + 0.5, values[len(values) // 2] * (0.004 if low else 8), name, color="#6B7686" if low else color,
                fontweight="bold", ha="left" if low else "center", va="center")
    ax.set(xlabel="Schicht (1 = am Bild)", ylabel="Größe des Gradienten", xlim=(0, len(values) + 1), ylim=(1e-12, 100))
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax.yaxis.set_major_formatter(_power)
    ax.minorticks_off()
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def animate_loss(curves, frames=24):
    """Loss of several networks during training."""
    curves = {name: np.convolve(v, np.ones(8) / 8, mode="valid") for name, v in curves.items()}
    n = len(next(iter(curves.values())))
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.axhline(math.log(2), color=GOLD_INK, ls=":", lw=2)
    ax.text(n * 0.005, 0.73, "Raten: 0,69", color=GOLD_INK)
    lines = [ax.plot([], [], lw=3, color=c, label=name)[0] for name, c in zip(curves, [GREY, NAVY])]
    ax.set(xlim=(0, n), ylim=(0, 0.95), xlabel="Trainingsschritt", ylabel="Verlust", yticks=[0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(lambda v, _: german(v, 1))
    ax.legend(loc="lower left")
    plt.tight_layout()

    def update(k):
        m = max(2, round(n * (k + 1) / frames))
        for line, values in zip(lines, curves.values()):
            line.set_data(range(m), values[:m])

    show_gif(fig, update, frames)


# ---------------------------------------------------------------- section 3: transfer learning

def imagenet_guess(network, image, top=3):
    """The classes a network trained on ImageNet sees in an image."""
    from torchvision.models import ResNet18_Weights
    names = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    p = run(network, image).softmax(1)[0]
    for value, k in zip(*p.topk(top)):
        print(f"{names[int(k)]:20s} {percent(value.item(), 0):>5}")


def plot_kernels(weights):
    """The 64 colour filter kernels of the first layer."""
    weights = weights.detach().cpu().numpy()
    fig, axes = plt.subplots(4, 16, figsize=(11, 3))
    for w, ax in zip(weights, axes.flat):
        w = w.transpose(1, 2, 0)
        ax.imshow((w - w.min()) / (w.max() - w.min()), interpolation="nearest")
        ax.axis("off")
    plt.subplots_adjust(0, 0, 1, 1, 0.08, 0.08)
    plt.show()


def plot_stages(network, image, picture):
    """Strongest feature maps of four stages of a ResNet for one image."""
    network.eval()
    maps, x = [], network.maxpool(network.relu(network.bn1(network.conv1(image))))
    for name, layer in [("Stufe 1", network.layer1), ("Stufe 2", network.layer2), ("Stufe 3", network.layer3), ("Stufe 4", network.layer4)]:
        x = layer(x)
        a = x[0].detach().cpu()
        best = a[:, 1:-1, 1:-1].std((1, 2)).argsort(descending=True)[:2]
        maps.append((f"{name}\n{a.shape[0]} Feature Maps\n{a.shape[1]} × {a.shape[2]} Werte", a[best].numpy()))
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.9))
    _grey(axes[0, 0], picture, "Eingang\n128 × 128 Pixel", size=12)
    axes[1, 0].axis("off")
    for col, (title, pair) in enumerate(maps, start=1):
        for row, m in enumerate(pair):
            axes[row, col].imshow(m, cmap="viridis", interpolation="nearest")
            axes[row, col].axis("off")
        axes[0, col].set_title(title, color=NAVY)
    plt.tight_layout()
    plt.show()


class SmallCNN(nn.Module):
    """A small network of our own (four convolution layers), trained from scratch."""

    def __init__(self):
        super().__init__()
        channels, layers = [1, 16, 32, 64, 64], []
        for a, b in zip(channels, channels[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, x):
        return self.fc(self.layers((x - 0.25) / 0.22).mean((2, 3)))


def _fit(model, x, y, lr, steps, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps)
    model.train()
    for _ in range(steps):
        batch = torch.tensor(rng.choice(len(x), 32), device=x.device)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model


def balanced(labels, n, seed):
    """Positions of n random images, half OK and half NOK."""
    rng, y = np.random.default_rng(seed), labels.cpu().numpy()
    return torch.tensor(np.concatenate([rng.choice(np.where(y == c)[0], n // 2, replace=False) for c in range(2)]), device=labels.device)


def _fine_tune(images, labels, seed, steps=40):
    """Pretrained ResNet-18 with a new head; all weights are trained, batch norm keeps its ImageNet values."""
    from torchvision.models import resnet18
    network = resnet18(weights="IMAGENET1K_V1", progress=False)
    network.fc = nn.Linear(512, 2)
    model = nn.Sequential(ImageNetInput(), network).to(images.device).eval()
    *stages, head = network.children()
    optimizer = torch.optim.AdamW([{"params": nn.Sequential(*stages).parameters()}, {"params": head.parameters()}])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [1e-4, 1e-3], total_steps=steps)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        batch = torch.tensor(rng.choice(len(images), 32), device=images.device)
        loss = F.cross_entropy(model(images[batch]), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model


def few_images(images, features, labels, test_images, test_features, test_labels, sizes=(10, 20, 50, 100, 400), repeats=3):
    """Accuracy of three methods for several numbers of training images: {name: array sizes x repeats}."""
    half, test_half = F.avg_pool2d(images, 2), F.avg_pool2d(test_images, 2)
    result = {"Feature Extraction": [], "Fine-Tuning": [], "eigenes CNN": []}
    for n in sizes:
        rows = {name: [] for name in result}
        for seed in range(repeats):
            pick = balanced(labels, n, seed)
            torch.manual_seed(42 + seed)
            head = _fit(nn.Linear(512, 2).to(labels.device), features[pick], labels[pick], 2e-3, 100, 1)
            rows["Feature Extraction"].append(accuracy(head, test_features, test_labels))
            tuned = _fine_tune(images[pick], labels[pick], 1)
            rows["Fine-Tuning"].append(accuracy(tuned, test_images, test_labels))
            own = _fit(SmallCNN().to(labels.device), half[pick], labels[pick], 2e-3, 70, 1)
            rows["eigenes CNN"].append(accuracy(own, test_half, test_labels))
        for name in result:
            result[name].append(rows[name])
    return {name: np.array(v) for name, v in result.items()}, list(sizes)


def plot_few_images(result, sizes, baseline):
    """Accuracy over the number of training images: mean and range."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for (name, v), color, shift in zip(result.items(), [NAVY, GOLD_INK, GREY], [0.95, 1, 1.05]):
        x, v = np.array(sizes) * shift, v * 100
        ax.vlines(x, v.min(1), v.max(1), color=color, lw=9, alpha=0.22)
        ax.plot(x, v.mean(1), "o-", color=color, lw=2.5, label=name)
    ax.axhline(baseline * 100, color=RED, ls="--", lw=1.4)
    ax.text(sizes[-1] * 1.1, baseline * 100 + 1, "immer NOK", color=RED, ha="right")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.minorticks_off()
    ax.set(xlabel="Trainingsbilder", ylabel="Trefferquote Test (%)", ylim=(50, 101))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.02))
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 4: the inspection model

def plot_result(y, p):
    """Confusion matrix and the probability of every test part."""
    notes = [["richtig\nfreigegeben", "Pseudo-\nausschuss"], ["Schlupf", "richtig\naussortiert"]]
    fills = [["#E3F1E9", "#FBEBD3"], ["#F6DAD6", "#E3F1E9"]]
    inks = [[GREEN, GOLD_INK], [RED, GREEN]]
    predicted = _predicted(p)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 1.55]})
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=fills[i][j]))
            ax.text(j, i - 0.12, np.sum((y == i) & (predicted == j)), ha="center", va="center", fontsize=24, fontweight="bold", color=inks[i][j])
            ax.text(j, i + 0.25, notes[i][j], ha="center", va="center", color="#333333")
    ax.set(xlim=(-0.5, 1.5), ylim=(1.5, -0.5), xlabel="Vorhersage des Modells", ylabel="Annotation", aspect="equal")
    ax.set_xticks(range(2), CLASS_NAMES)
    ax.set_yticks(range(2), CLASS_NAMES)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{np.sum(predicted == y)} von {len(y)} richtig", color=NAVY)
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(y))
    right = predicted == y
    for ok, color, size in [(True, GREEN, 34), (False, RED, 90)]:
        bx.scatter(p[right == ok], (y + jitter)[right == ok], s=size, color=color, alpha=0.75, edgecolor="white", lw=0.6, zorder=3)
    bx.axvline(0.5, color=GREY, ls="--", lw=1.5)
    bx.set(xlim=(-0.03, 1.03), ylim=(1.5, -0.5), xlabel="Wahrscheinlichkeit für NOK", ylabel="Annotation", xticks=[0, 0.25, 0.5, 0.75, 1])
    bx.set_xticklabels(["0", "0,25", "0,5", "0,75", "1"])
    bx.set_yticks(range(2), CLASS_NAMES)
    bx.set_title("133 Testteile", color=NAVY)
    plt.tight_layout()
    plt.show()


def show_predictions(images, y, p, per_class=6, seed=5):
    """Random test parts of both classes with the prediction of the model."""
    rng, predicted = np.random.default_rng(seed), _predicted(p)
    fig, axes = plt.subplots(2, per_class, figsize=(11, 4.4))
    for c in range(2):
        for ax, i in zip(axes[c], rng.choice(np.where(y == c)[0], per_class, replace=False)):
            color = GREEN if predicted[i] == y[i] else RED
            _grey(ax, images[i], f"{CLASS_NAMES[predicted[i]]} ({_sure(p[i])})", color)
            _frame(ax, color)
        axes[c, 0].text(-0.12, 0.5, f"Annotation {CLASS_NAMES[c]}", transform=axes[c, 0].transAxes, rotation=90, ha="right", va="center",
                        fontweight="bold", fontsize=13, color=NAVY)
    plt.subplots_adjust(0.04, 0.01, 0.995, 0.92, 0.08, 0.2)
    _show_photo(fig)


def plot_light(values):
    """Accuracy with normal and with half the light: {name: (normal, dark)}."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for k, (shift, color, label) in enumerate([(-0.2, NAVY, "normales Licht"), (0.2, GOLD_INK, "halbes Licht")]):
        shares = [v[k] for v in values.values()]
        bars = ax.barh(np.arange(len(values)) + shift, [100 * v for v in shares], 0.36, color=color, label=label)
        ax.bar_label(bars, [percent(v, 0) for v in shares], padding=5, fontweight="bold")
    ax.set_yticks(range(len(values)), list(values))
    ax.invert_yaxis()
    ax.set(xlim=(0, 112), xticks=[0, 25, 50, 75, 100], xlabel="Trefferquote Test (%)")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- section 5: explanations

def show_cams(images, cams, y, p):
    """Test parts (top) and their heat maps (bottom)."""
    predicted = _predicted(p)
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(11, 22 / n + 0.7))
    for k in range(n):
        color = GREEN if predicted[k] == y[k] else RED
        _grey(axes[0, k], images[k], f"Annotation {CLASS_NAMES[y[k]]}", NAVY)
        _heat(axes[1, k], images[k], cams[k], f"Vorhersage {CLASS_NAMES[predicted[k]]}", color)
    plt.subplots_adjust(0.005, 0.01, 0.995, 0.93, 0.06, 0.16)
    _show_photo(fig)


def scale_map(heat):
    """Heat map as an array with values 0 to 1."""
    heat = heat.detach().cpu().squeeze().numpy() if torch.is_tensor(heat) else np.asarray(heat)
    return heat / (heat.max() + 1e-8)


def last_maps(model, image):
    """The 512 feature maps of the last stage of ResNet-18."""
    *before, network = model.eval()
    for layer in [*before, *list(network.children())[:-2]]:
        image = layer(image)
    return image


def compare_cams(images, cams):
    """Images (top) and the heat maps of several models: {name: list of heat maps}."""
    fig, axes = plt.subplots(1 + len(cams), len(images), figsize=(8.6, 1.82 * (1 + len(cams))))
    for k, image in enumerate(images):
        _grey(axes[0, k], image)
        for row, heats in zip(axes[1:], cams.values()):
            _heat(row[k], image, heats[k])
    for ax, name in zip(axes[:, 0], ["Testteil", *cams]):
        ax.text(-0.1, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontweight="bold", fontsize=13, color=NAVY)
    plt.subplots_adjust(0.17, 0.01, 0.995, 0.99, 0.04, 0.04)
    _show_photo(fig)


def add_square(images):
    """White square in the top left corner of every image."""
    images = images.clone()
    images[:, :, SQUARE[0], SQUARE[1]] = 1
    return images
