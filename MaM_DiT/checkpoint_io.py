"""CPU checkpoint loading for training and inference."""
import argparse
import torch


def load_dit_checkpoint(path, *, trusted_legacy=False):
    # Older releases saved argparse.Namespace rather than its plain dictionary.
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is not None:
        with safe_globals([argparse.Namespace]):
            return torch.load(path, map_location="cpu", weights_only=True)
    # PyTorch 2.2 has no scoped allowlist. Never enable pickle implicitly.
    return torch.load(path, map_location="cpu", weights_only=not trusted_legacy)
