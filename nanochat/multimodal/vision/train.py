"""Train a supervised vision model."""

from ..runner import cli
from ..runner import train as _train
from .data import SPEC


def train(*, config, data, out, device="cpu", epochs=1, lr=0.001, resume=None):
    return _train(SPEC, config=config, data=data, out=out, device=device, epochs=epochs, lr=lr, resume=resume)


if __name__ == "__main__":
    cli(SPEC, "train")
