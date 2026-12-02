from .vae import VanillaVAE

MODELS = {
    "VanillaVAE": VanillaVAE,
}

def build_model(name: str, **kwargs):
    if name not in MODELS:
        raise ValueError(f"Unknown model name: '{name}'. Available models: {list(MODELS)}.")
    return MODELS[name](**kwargs)