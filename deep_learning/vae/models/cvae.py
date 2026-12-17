import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from typing import List, Dict, Any
from .base import BaseVAE

class ConditionalVAE(BaseVAE):
    """
    Conditional variational autoencoder (CVAE) implementation suitable for MNIST dataset.
    The code implements a Gaussian posterior, and a Bernoulli generative model.

    `x` is the condition, i.e. image label: the digit's class as a one-hot vector of length 10.
    `y` is the image output: 28x28 grayscale image that we wish to generate.
    `z` is the latent variable.

    Encoder q_{phi}(z|x,y): takes an image y and its label x, and outputs the mean and log-variance of a Gaussian over z.
    Decoder p_{theta}(y|x,z): takes a latent code z and label x, and outputs the parameters of a Bernoulli distribution over pixels.
    Prior p_{theta}(z|x): takes a label x, and produces parameters of Gaussian distribution over latent codes z. Used at generation time.
    """

    def __init__(
            self,
            img_channels: int,
            latent_dim: int,
            hidden_dims: List,
            img_size: int,
            num_classes: int,
            **kwargs
        ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.img_size = img_size
        in_channels = img_channels + 1 # extra channel for image labels

        # layer for transforming one-hot label vector into an extra image channel
        self.embed_label = nn.Linear(num_classes, img_size * img_size)

        # build encoder
        modules = []
        prev = img_channels + 1
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(prev, out_channels=h_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU()
                )
            )
            prev = h_dim
        self.encoder = nn.Sequential(*modules)

        # infer flattened size with dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, img_size, img_size)
            dummy_out = self.encoder(dummy)
            self.enc_final_shape = dummy_out.shape[1:]
            flat_dim = torch.flatten(dummy_out, start_dim=1).shape[1]

        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        # build decoder
        rev = hidden_dims[::-1]
        modules = []

        self.decoder_input = nn.Linear(latent_dim + num_classes, flat_dim)

        for i in range(len(rev) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(rev[i], out_channels=rev[i+1], kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.ReLU()
                )
            )
        self.decoder = nn.Sequential(*modules)

        self.decoder_output = nn.Sequential(
            nn.ConvTranspose2d(rev[-1], img_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

        # sanity check output image y dimensions
        with torch.no_grad():
            dummy = torch.zeros(1, latent_dim)
            dummy_labels = torch.zeros(1, num_classes)
            dummy_out = self.decode(dummy, dummy_labels)
            assert dummy_out.shape == (1, img_channels, img_size, img_size)

        # build prior network
        self.prior_net = nn.Sequential(
            nn.Linear(num_classes, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU()
        )
        self.prior_mu = nn.Linear(16, latent_dim)
        self.prior_logvar = nn.Linear(16, latent_dim)

    def encode(self, imgs: Tensor, labels=None, **kwargs) -> List[Tensor]:
        """
        Encode label x and image y into the parameters of the Gaussian posterior q_{phi}(z|x,y).
        Args:
            imgs: Input images of shape [N, C, H, W], where C is the number of channels in the image
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            A list ``[mu, logvar]``, each of shape [N, latent_dim]
        """
        labels = self._prepare_labels(labels)
        emb_label = self.embed_label(labels)
        emb_label = emb_label.view(-1, 1, self.img_size, self.img_size)
        result = torch.cat([imgs, emb_label], dim=1)
        result = self.encoder(result)
        result = torch.flatten(result, start_dim=1)
        mu = self.fc_mu(result)
        logvar = self.fc_logvar(result)
        return [mu, logvar]

    def decode(self, z: Tensor, labels=None, **kwargs) -> Tensor:
        """
        Decode latent codes z and image labels x into the parameters of the Bernoulli likelihood p_{theta}(y|x,z).
        Args:
            z: Input latent codes; tensor of shape [N, latent_dim]
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            A tensor of probabilities per pixel [N, C, H, W], in [0, 1]
        """
        labels = self._prepare_labels(labels)
        result = torch.cat([labels, z], dim=1)
        result = self.decoder_input(result)
        result = result.view(-1, *self.enc_final_shape)
        result = self.decoder(result)
        result = self.decoder_output(result)
        return result

    def _prepare_labels(self, labels: Tensor) -> Tensor:
        """Accepts class indices [N] or one-hot [N, num_classes]; returns float one-hot on the model's device."""
        if labels is None:
            raise ValueError("ConditionalVAE requires labels; pass labels=... to forward/encode/decode/sample.")
        labels = labels.to(next(self.parameters()).device)
        if labels.dim() == 1:
            labels = F.one_hot(labels.long(), self.num_classes)
        elif labels.dim() != 2 or labels.shape[1] != self.num_classes:
            raise ValueError(f"labels must have shape [N] or [N, {self.num_classes}], got {tuple(labels.shape)}")
        return labels.float()
        

    def prior(self, labels: Tensor) -> List[Tensor]:
        """
        Prior network forward pass.
        Args:
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            A list ``[mu, logvar]``, each of shape [N, latent_dim]
        """
        labels = self._prepare_labels(labels)
        result = self.prior_net(labels)
        mu = self.prior_mu(result)
        logvar = self.prior_logvar(result)
        return [mu, logvar]

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Reparameterization trick: sample from Gaussian posterior z ~ q_{phi}(z|x,y) = N(mu, var) in a differentiable manner,
        by sampling from eps ~ N(0, 1) and externalizing randomness.
        Args:
            mu: mean of Gaussian posterior q_{phi}(z|x,y)
            logvar: log-variance of Gaussian posterior q_{phi}(z|x,y)
        Returns:
            A tensor of shape [N, latent_dim], representing sample codes in latent space
        """
        # compute Cholesky decomposition L; the diagonal (factorized) case, where std plays the role of the diagonal L
        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        return mu + std * eps

    def forward(self, imgs: Tensor, labels=None, **kwargs) -> Dict:
        """
        Given images y and labels x, compute encoder forward pass z ~ q_{phi}(z|x,y), decoder forward pass y ~ p_{theta}(y|x,z).
        Args:
            imgs: A tensor of shape [N, C, H, W], representing a batch of images y
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            A dict of tensors ``{probabilities per pixel, original images y, mean of Gaussian posterior, log-variance of Gaussian posterior, mean of Gaussian prior, log-variance of Gaussian prior}``
        """
        mu_q, logvar_q = self.encode(imgs, labels)

        # differentiable sampling step
        z = self.reparameterize(mu_q, logvar_q)

        # prior network forward pass
        mu_p, logvar_p = self.prior(labels)

        result = {
            "recon": self.decode(z, labels),
            "imgs": imgs,
            "mu_q": mu_q,
            "logvar_q": logvar_q,
            "mu_p": mu_p,
            "logvar_p": logvar_p,
        }

        return result

    def loss_function(self, outputs: Dict, **kwargs) -> Dict:
        """
        Compute ELBO objective for CVAE with Gaussian posterior, Bernoulli likelihood, and Gaussian prior.
        OG VAE paper derives exact closed form KL term inside ELBO, by deriving closed-form KL divergence when both posterior and prior are Gaussian.
        The reconstruction term inside ELBO is an unbiased estimate.
        Args:
            outputs: dict containing the following:
                y_recon: reconstructed image probability y_recon
                y: input images [N, C, H, W]
                mu_q: mean of Gaussian posterior
                logvar_q: log-variance of Gaussian posterior
                mu_p: mean of Gaussian prior
                logvar_p: log-variance of Gaussian prior
        Returns:
            A dictionary containing loss, reconstruction loss, KL divergence
        """
        y_recon, y = outputs["recon"], outputs["imgs"]
        mu_q, logvar_q, mu_p, logvar_p = outputs["mu_q"], outputs["logvar_q"], outputs["mu_p"], outputs["logvar_p"]

        N = y.shape[0]

        # first part of ELBO loss: reconstruction loss
        loss_recon = F.binary_cross_entropy(y_recon, y, reduction="sum") / N

        # second part of ELBO loss: KL divergence between Gaussian posterior and prior
        loss_kl = torch.sum(0.5 * (logvar_p - logvar_q) + (logvar_q.exp() + (mu_q - mu_p).pow(2))/(2 * logvar_p.exp()) - 0.5) / N

        return {'loss': loss_recon + loss_kl, 'recon': loss_recon, 'kl': loss_kl}

    def sample(self, num_samples: int, device: int, labels=None, **kwargs) -> Tensor:
        """
        Sampling from generative model: sample from latent space prior distribution z ~ p_{theta}(z|x) conditioned on image label x,
        decode the latent code samples y ~ p_{theta}(y|x,z), and return generated images y.
        Args:
            num_samples: integer representing number of desired samples
            device: integer for current device
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            Sample reconstructed image probabilities of shape [num_samples, C, H, W]
        """
        labels = self._prepare_labels(labels)
        if labels.shape[0] != num_samples:
            raise ValueError(f"num_samples={num_samples} but got {labels.shape[0]} labels")
        mu, logvar = self.prior(labels)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, labels)

    def generate(self, imgs: Tensor, labels=None, **kwargs) -> Tensor:
        """
        Given an image label x and image y, output the reconstructed image y.
        Args:
            imgs: images [N, C, H, W]
            labels: One-hot vector labels corresponding to images, shape [N, num_classes] or integer class indices
        Returns:
            Reconstructed images [N, C, H, W]
        """
        return self.forward(imgs, labels, **kwargs)["recon"]