import argparse
import json
from pathlib import Path

import numpy as np
import torch
from models import build_model
from dataset import load_vae_dataset
from utils import save_image_grid, reconstruct

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained VAE checkpoint.")
    parser.add_argument("checkpoint", help="path to trained VAE checkpoint, e.g. logs/VanillaVAE/checkpoint.pt")
    args = parser.parse_args()

    # load trained VAE model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    params = dict(checkpoint["config"]["model_params"])
    name = params.pop("name")
    vae = build_model(name, **params)
    vae = vae.to(device)
    vae.load_state_dict(checkpoint["model_state"])

    # evaluate on test dataset
    vae.eval()
    _, test_dataloader = load_vae_dataset(**checkpoint["config"]["data_params"])

    totals, num_batches = {}, 0

    with torch.no_grad():
        for img_batch, labels_batch in test_dataloader:
            img_batch, labels_batch = img_batch.to(device), labels_batch.to(device)
            outputs = vae(img_batch, labels_batch)
            loss = vae.loss_function(outputs)

            for key, value in loss.items():
                totals[key] = totals.get(key, 0.0) + value.item()
            num_batches += 1

    test_losses = {key: value / num_batches for key, value in totals.items()}

    parent_path = Path(args.checkpoint).parent
    out_path = parent_path / "test_losses.json"
    results = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint.get("epoch"),
        "num_batches": num_batches,
        "test_losses": test_losses,
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved test losses to {out_path}")
    print(json.dumps(test_losses, indent=2))

    # visualize reconstructions
    images, labels = next(iter(test_dataloader))
    images, labels = images[:50], labels[:50]

    save_image_grid(images, parent_path / "original_images.png", title="Original images")

    recon = reconstruct(images, labels, vae, device)
    save_image_grid(recon, parent_path / "reconstructions.png", title="Reconstructions")

    # sample latent vector from prior (VAE as a generator)
    with torch.no_grad():
        labels_sample = torch.arange(10).repeat_interleave(10)

        # sample latent vectors from the normal distribution and decode
        img_recon = vae.sample(100, device, labels_sample)
        img_recon = img_recon.cpu()

    save_image_grid(img_recon, parent_path / "prior_samples.png", title="Samples from the prior")

    # show latent space
    if getattr(vae, "num_classes", None) is None:  # unconditional models only
        latent_dim = vae.latent_dim
        if latent_dim != 2:
            print(f"latent_dim is {latent_dim}, need 2 for the latent space plot. Skipping.")
        else:
            with torch.no_grad():
                # create a sample grid in 2d latent space
                latent_x = np.linspace(-1.5, 1.5, 20)
                latent_y = np.linspace(-1.5, 1.5, 20)
                latents = torch.FloatTensor(len(latent_y), len(latent_x), 2)
                for i, lx in enumerate(latent_x):
                    for j, ly in enumerate(latent_y):
                        latents[j, i, 0] = lx
                        latents[j, i, 1] = ly
                latents = latents.view(-1, 2)  # flatten grid into a batch

                # reconstruct images from the latent vectors
                latents = latents.to(device)
                image_recon = vae.decode(latents)
                image_recon = image_recon.cpu()

            save_image_grid(image_recon, parent_path / "latent_space_2d.png", nrow=20, title="2D latent space")

if __name__ == "__main__":
    main()