"""Show images and animations."""
import base64
import importlib
import io
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from PIL import Image

from .style import NAVY, compact


def ensure(module, package=None):
    """Install a package only if it is missing."""
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package or module], check=False)


def show_images(images, titles=None, cols=None, size=2.6, cmap="gray", vmin=0, vmax=255, colors=None, title=None):
    """Show one or more images side by side. Use vmin=None, vmax=None to scale each image on its own."""
    images = [images] if isinstance(images, np.ndarray) and images.ndim == 2 else list(images)
    cols = cols or min(len(images), 6)
    rows = int(np.ceil(len(images) / cols))
    extra = 0.4 if titles else 0.05
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * (size + extra)), squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k], cmap=cmap, vmin=vmin, vmax=vmax)
            if titles:
                ax.set_title(titles[k], color=colors[k] if colors else NAVY)
    if title:
        fig.suptitle(title, color=NAVY, fontweight="bold")
    plt.tight_layout()
    plt.show()


def show_gif(fig, update, frames, interval=150, dpi=72, colors=64):
    """Animation as a looping picture: calls update(k) for every frame; visible without running the cell."""
    interval = max(350, int(interval * 1.6))          # calm pace
    fig.set_dpi(dpi)
    pictures = []
    for k in range(frames):
        update(k)
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        pictures.append(frame.quantize(colors, dither=Image.Dither.NONE))
    plt.close(fig)
    buffer = io.BytesIO()
    pictures[0].save(buffer, "GIF", save_all=True, append_images=pictures[1:],
                     duration=[interval] * (frames - 1) + [max(1500, 2 * interval)], loop=0, optimize=True)
    display({"image/png": base64.b64encode(buffer.getvalue()).decode(), "text/plain": "Animation"},
            metadata=compact(fig, "image/png"), raw=True)
