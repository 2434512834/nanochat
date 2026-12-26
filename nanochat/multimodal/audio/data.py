from ..records import Modality
from .model import Encoder
from .processor import process_audio


def read_sample(record, task, width=32):
    return (process_audio(record.media("audio")),)


SPEC = Modality("audio", Encoder, read_sample, ("sound", "asr"))
