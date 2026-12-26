"""Infer a supervised vision model."""

from ..runner import cli, predict
from .data import SPEC


def infer(*, data, checkpoint, device="cpu"):
    return predict(SPEC, data=data, checkpoint=checkpoint, device=device)


if __name__ == "__main__":
    cli(SPEC, "infer")
