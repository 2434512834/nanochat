def select_microbatch(profile, total, length, world_size, current):
    """Keep the token budget and choose a divisor."""
    if total <= 0 or length <= 0 or total % (length * world_size):
        return current
    sequences = total // (length * world_size)
    size = min(profile.microbatch, current) if profile else current
    while size > 1 and sequences % size:
        size //= 2
    return size
