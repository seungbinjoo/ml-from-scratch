import torch
import torchvision.utils
import numpy as np
import matplotlib.pyplot as plt


def to_img(x):
    return x.clamp(0, 1)


def save_image_grid(images, path, nrow=10, padding=5, title=None):
    """Arrange images in a grid and save it to `path`."""
    grid = torchvision.utils.make_grid(to_img(images), nrow=nrow, padding=padding)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(np.transpose(grid.numpy(), (1, 2, 0)))
    ax.axis("off")
    if title:
        ax.set_title(title)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def reconstruct(images, labels, model, device):
    """Run images through the VAE and return the reconstructions on the CPU."""
    outputs = model(images.to(device), labels.to(device))
    return outputs["recon"].cpu()