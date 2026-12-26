from ..image.processor import process_image
from ..records import Modality
from .model import Encoder
from .processor import process_pair


def read_sample(record, task, size=32, patch_size=8, width=32):
    image = record.media("image")
    if task in ("vqa", "chart"):
        return process_pair(image, record.field("question"), size)
    return (process_image(image, size),)


SPEC = Modality("vision", Encoder, read_sample, ("classification", "ocr", "vqa", "chart"))
