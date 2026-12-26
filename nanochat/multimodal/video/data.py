from ..audio.processor import read_wave
from ..records import Modality
from .model import Encoder
from .processor import align_audio, decode_video


def read_sample(record, task, size=32, patch_size=8, max_frames=16, width=32):
    frames, times = decode_video(record.media("video"), size, max_frames)
    if task == "alignment":
        waveform = read_wave(record.media("audio"))
        return frames, align_audio(waveform, times, record.optional("offset_ms", 0))
    return (frames,)


SPEC = Modality("video", Encoder, read_sample, ("temporal", "alignment"))
