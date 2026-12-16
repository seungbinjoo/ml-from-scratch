from abc import abstractmethod, ABC
from torch import nn
from torch import Tensor
from typing import Any, Dict, List

class BaseVAE(nn.Module, ABC):

    @abstractmethod
    def encode(self, imgs: Tensor, labels=None, **kwargs) -> List[Tensor]:
        """Takes `input` tensor. Returns a list of tensors (representing parameters of a distribution)."""
        pass

    @abstractmethod
    def decode(self, z: Tensor, labels=None, **kwargs) -> Tensor:
        """Takes `z` latent codes tensor."""
        pass

    @abstractmethod
    def forward(self, imgs: Tensor, labels=None, **kwargs) -> Dict:
        """Takes images and labels. Returns a dict that loss_function() accepts."""
        pass

    @abstractmethod
    def loss_function(self, outputs: Dict, **kwargs) -> Dict:
        """Takes `outputs` dict returned by forward(). Returns dict with at least a `loss` key."""
        pass

    @abstractmethod
    def sample(self, num_samples: int, device: int, labels=None, **kwargs) -> Tensor:
        """Returns a tensor of samples with `num_samples` samples."""
        pass

    @abstractmethod
    def generate(self, imgs: Tensor, labels=None, **kwargs) -> Tensor:
        """Returns a reconstructed x tensor."""
        pass