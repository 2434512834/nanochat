from ..records import Modality
from .model import Encoder
from .processor import process_image


def read_sample(record, task, size=32, patch_size=8, width=32):
    return (process_image(record.media("image"), size),)


SPEC = Modality("image", Encoder, read_sample, ("classification",))
