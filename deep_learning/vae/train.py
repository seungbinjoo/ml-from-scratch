import hydra
from omegaconf import OmegaConf, DictConfig
from pathlib import Path
from tqdm import tqdm

import torch
from models import build_model
from dataset import load_vae_dataset
import matplotlib.pyplot as plt

@hydra.main(config_path="configs", config_name="vae")
def main(cfg: DictConfig):
    model_params = OmegaConf.to_container(cfg.model_params)
    name = model_params.pop("name")
    vae = build_model(name, **model_params)

    device = torch.device("cuda" if cfg.exp_params.use_gpu and torch.cuda.is_available() else "cpu")
    vae = vae.to(device)

    trainer_params = OmegaConf.to_container(cfg.trainer_params)
    num_epochs = trainer_params.pop("num_epochs")
    optimizer = torch.optim.Adam(vae.parameters(), **trainer_params)

    vae.train()

    data_params = OmegaConf.to_container(cfg.data_params)
    train_dataloader, _ = load_vae_dataset(**data_params)

    train_loss_avgs = {
        "loss": [],
        "recon": [],
        "kl": [],
    }

    print("Begin training loop...")
    for epoch in tqdm(range(num_epochs)):
        train_loss_avgs.append(0)
        num_batches = 0

        for img_batch, labels_batch in train_dataloader:

            # forward pass: encode and decode
            img_batch, labels_batch = img_batch.to(device), labels_batch.to(device)
            result_dict = vae(img_batch, labels_batch)

            # compute VAE loss
            loss = vae.loss_function(result_dict)

            # backpropagation
            optimizer.zero_grad()
            loss['loss'].backward()

            # one step of the optimizer
            optimizer.step()

            # logging
            for k in train_loss_avgs.keys():
                train_loss_avgs[k][-1] += loss[k].item()
            num_batches += 1

        for k in train_loss_avgs.keys():
            train_loss_avgs[k][-1] /= num_batches

        print(f"Epoch {epoch} / {num_epochs}. loss: {loss['loss']/num_batches}. Average reconstruction loss: {loss['recon']/num_batches}. Average kl loss: {loss['kl']/num_batches}.")

    # save training curve
    fig = plt.figure()
    plt.plot(train_loss_avgs)
    plt.xlabel("Epochs")
    plt.ylabel("Training loss")

    save_dir = Path(cfg.logging_params.save_dir) / cfg.logging_params.name
    save_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_dir / "train_loss.png", dpi=200)
    plt.close(fig)

    # save model checkpoint
    checkpoint = {
        "model_state": vae.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "config": OmegaConf.to_container(cfg, resolve=True)
    }
    torch.save(checkpoint, save_dir / "checkpoint.pt")
    print(f"Checkpoint saved at {save_dir}")

if __name__ == "__main__":
    main()