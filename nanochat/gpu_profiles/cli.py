from .detect import MODELS, normalize
from .schema import Optimizations
from dataclasses import fields


def add_gpu_model(parser):
    parser.add_argument("--gpu-model", type=normalize, choices=("auto", *MODELS), default="auto",
                        help="Match a training profile to the rank-local GPU")


def add_optimizations(parser):
    for field in fields(Optimizations):
        parser.add_argument("--" + field.name.replace("_", "-"), choices=("on", "off"),
                            help="Override the GPU profile. Required optimizations fail if unavailable.")
