"""Optional parameter-free residual over disjoint blocks of layers."""


def cross_layer(x, start, gated=False):
    if gated:
        # Content-dependent, normalized interpolation over residual spans.
        gate = (x.float() * start.float()).mean(-1, keepdim=True).sigmoid().to(x.dtype)
        return start.lerp(x, gate)
    return (x + start) * (2**-0.5)
