"""Position interpolation and frequency-dependent NTK scaling."""
def scale_frequencies(freq, channels, dim, config):
    if config.rope_mode == "linear":
        return freq / config.rope_factor
    if config.rope_mode == "ntk":
        return freq * config.rope_factor ** (-channels / (dim - 2))
    return freq
