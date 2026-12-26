"""Evaluate a supervised vision model."""

from ..runner import cli, predict
from .data import SPEC


def evaluate(*, data, checkpoint, device="cpu"):
    return predict(SPEC, data=data, checkpoint=checkpoint, device=device, evaluate=True)


if __name__ == "__main__":
    cli(SPEC, "evaluate")
