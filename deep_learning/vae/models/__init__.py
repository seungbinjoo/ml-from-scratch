from .base import BaseVAE
from .vae import VanillaVAE
from .cvae import ConditionalVAE

MODELS = {
    "VanillaVAE": VanillaVAE,
    "ConditionalVAE": ConditionalVAE,
}

def build_model(name: str, **kwargs):
    if name not in MODELS:
        raise ValueError(f"Unknown model name: '{name}'. Available models: {list(MODELS)}.")
    return MODELS[name](**kwargs)