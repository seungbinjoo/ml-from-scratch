import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from typing import List, Any

class ConditionalVAE(nn.Module):
    """
    Conditional variational autoencoder (CVAE) implementation suitable for MNIST dataset.
    The code implements a Gaussian posterior, and a Bernoulli generative model.

    `x` is the condition, i.e. image label: the digit's class as a one-hot vector of length 10.
    `y` is the image output: 28x28 grayscale image that we wish to generate.
    `z` is the latent variable.

    Encoder q_{phi}(z|x,y): takes an image y and its label x, and outputs the mean and log-variance of a Gaussian over z.
    Decoder p_{theta}(y|x,z): takes a latent code z and label x, and outputs the parameters of a Bernoulli distribution over pixels.
    Prior p_{theta}(z|x): takes a label x, and produces a latent code z. Used at generation time.
    """

    def __init__(
            self,
            in_channels: int,
            latent_dim: int,
            hidden_dims: List,
            img_size: int,
            num_classes: int,
            **kwargs
        ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        input_channels = in_channels + 1 # extra channel for image labels

        # layer for transforming one-hot label vector into an extra image channel
        self.embed_label = nn.Linear(num_classes, img_size * img_size)

        # build encoder
        modules = []
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim, kernel_size=3, stride=2, padding=1),
                    nn.ReLU()
                )
            )
            in_channels = h_dim
        self.encoder = nn.Sequential(*modules)

        # infer flattened size with dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, img_size, img_size)
            dummy_out = self.encoder(dummy)
            self.enc_final_shape = dummy_out.shape[1:]
            flat_dim = torch.flatten(dummy_out, start_dim=1).shape[1]

        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        # build decoder
        rev = hidden_dims[::-1]
        modules = []

        self.decoder_input = nn.Linear(latent_dim, flat_dim)

        for i in range(len(rev) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(rev[i], out_channels=rev[i+1], kernel_size=3, stride=2, padding=1, output_padding=1),
                    nn.ReLU()
                )
            )
        self.decoder = nn.Sequential(*modules)

        self.decoder_output = nn.Sequential(
            nn.ConvTranspose2d(rev[-1], input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def encode(self, input: Tensor) -> List[Tensor]:
        """
        Encode label x and image y into the parameters of the Gaussian posterior q_{phi}(z|x,y).
        Args:
            input: Input images of shape [N, C+1, H, W], where C is the number of channels in the image, and C+1 accounts for extra channel representing the transformed labels
        Returns:
            A list ``[mu, logvar]``, each of shape [N, latent_dim]
        """
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)
        mu = self.fc_mu(result)
        logvar = self.fc_logvar(result)
        return (mu, logvar)

    def decode(self, input: Tensor) -> Any:
        """
        Decode latent codes z and image labels x into the parameters of the Bernoulli likelihood p_{theta}(y|x,z).
        Args:
            input: Input latent code concatenated with image labels; tensor of shape [N, latent_dim + num_classes]
        Returns:
            A tensor of probabilities per pixel [N, C, H, W], in [0, 1]
        """
        result = self.decoder_input(input)
        result = result.view(-1, *self.enc_final_shape)
        result = self.decoder(result)
        result = self.decoder_output(result)
        return result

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

    def forward(self, input: Tensor) -> Tensor:
        """
        Given images y and labels x, compute encoder forward pass, decoder forward pass.
        Args:
            inputs: A tensor of shape [N, C, H, W], representing a batch of data points, i.e., images
        Returns:
            A list of tensors ``[probabilities per pixel, original input images, mean of Gaussian posterior, log-variance of Gaussian posterior]``
        """
        mu, logvar = self.encode(input)

        # differentiable sampling step
        z = self.reparameterize(mu, logvar)

        return [self.decode(z), input, mu, logvar]

    def loss_function(self, y_recon: Tensor, y: Tensor, mu: Tensor, logvar: Tensor, **kwargs) -> Tensor:
        """
        Compute ELBO objective for CVAE with Gaussian posterior, Bernoulli likelihood, and Gaussian prior.
        OG VAE paper derives exact closed form KL term inside ELBO, by deriving closed-form KL divergence when both posterior and prior are Gaussian.
        The reconstruction term inside ELBO is an unbiased estimate.
        Args:
            y_recon: reconstructed image probability y_recon
            y: input images [N, C, H, W]
            mu: mean of Gaussian posterior
            logvar: log-variance of Gaussian posterior
        Returns:
            A dictionary containing loss, reconstruction loss, KL divergence
        """
        N = y.shape[0]

        # first part of ELBO loss: reconstruction loss
        loss_recon = F.binary_cross_entropy(y_recon, y, reduction="sum") / N

        # second part of ELBO loss: KL divergence between Gaussian posterior and prior
        loss_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / N

        return {'loss': loss_recon + loss_kl, 'recon': loss_recon, 'kl': loss_kl}

    def sample(self, x: Tensor, num_samples: int, current_device: int, **kwargs) -> Tensor:
        """
        Sampling from generative model: sample from latent space prior distribution, decode the latent code samples, and return reconstructed images.
        Args:
            x: image label, as a one-hot vector
            num_samples: integer representing number of desired samples
            current_device: integer for current device
        Returns:
            Sample reconstructed image probabilities of shape [num_samples, C, H, W]
        """
        z = torch.randn(num_samples, self.latent_dim)
        z = z.to(current_device)
        return self.decode(z)

    def generate(self, x: Tensor, **kwargs) -> Tensor:
        """
        Given an image label x and image y, output the reconstructed image y.
        Args:
            x: input labels as one-hot vectors, x of shape [N, num_classes]
        Returns:
            Reconstructed images [N, C, H, W]
        """
        return self.forward(x)[0]