"""Run a short GLSKF completion on a subsampled version of the bundled RGB image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from glskf import GLSKF


def load_airplane(stride=1):
    """Read the image and mask on the same spatial grid."""
    data = Path(__file__).resolve().parent / "data"
    with Image.open(data / "original" / "airplane.tiff") as source:
        image = np.array(source)
    mask = loadmat(data / "mask" / "img512_90RM.mat")["Omega"]
    return image[::stride, ::stride, :], mask[::stride, ::stride, :]


def plot_completion(image, mask, completed, local_component, global_component):
    """Show the four panels used in the full-resolution reference notebook."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8, 8), tight_layout=True)
    panels = [
        (image * mask, f"Observed data, {1 - mask.mean():.0%} RM"),
        (completed, "Completed data"),
        (global_component, "Global component"),
        (local_component, "Local component"),
    ]
    for ax, (values, title) in zip(axes.flat, panels):
        ax.imshow(np.minimum(255, np.abs(values)).astype(np.uint8))
        ax.set_title(title)
        ax.set_axis_off()
    return fig, axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("glskf-demo.png"),
                        help="Output figure (default: glskf-demo.png)")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    # A stride of four keeps the whole airplane in view. Express the spatial
    # kernel lengths and the taper range in units of the coarser grid.
    stride = 2
    image, mask = load_airplane(stride=stride)
    print(f"{image.shape[0]} × {image.shape[1]} RGB image, {1 - mask.mean():.2%} missing")
    np.random.seed(6)
    completed, local_component, global_component = GLSKF(
        image, mask,
        lengthscaleU=np.full(2, 30 / stride), lengthscaleR=np.full(2, 5 / stride),
        varianceU=np.ones(2), varianceR=np.ones(2), tapering_range=20 / stride,
        d_MaternU=3, d_MaternR=3, R=15, rho=20, gamma=5,
        maxiter=20, K0=14, epsilon=1e-4,
    )
    fig, _ = plot_completion(image, mask, completed, local_component, global_component)
    fig.savefig(args.output, dpi=120)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
