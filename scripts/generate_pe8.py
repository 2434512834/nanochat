"""Generate the eight-step schedule from Polar Express, Appendix A, implementation 2."""
import numpy as np


def schedule(low=1e-3, cushion=0.02407327424182761):
    high = 1.0
    for step in range(8):
        left = max(low, high * cushion)
        if high - left < 1e-3:
            coeff = np.array([15/8, -10/8, 3/8]) / high ** np.array([1, 3, 5])
        else:
            points = np.linspace(left, high, 5)[[0, 1, 3, 4]]
            for _ in range(50):
                mat = np.column_stack([points, points**3, points**5, [1, -1, 1, -1]])
                a, b, c, err = np.linalg.solve(mat, np.ones(4))
                extrema = np.sqrt(np.sort(np.roots([5*c, 3*b, a])))
                if np.max(abs(extrema - points[1:3])) < 1e-11:
                    break
                points[1:3] = extrema
            else:
                raise ArithmeticError("Minimax fit failed to converge")
            coeff = np.array([a, b, c])
        bounds = np.array([low, high])[:, None] ** [1, 3, 5]
        coeff *= 2 / (bounds @ coeff).sum()
        # Leave headroom for BF16 rounding between successive polynomials.
        safety = 1.02 if step < 7 else 1.0
        yield tuple(map(float, coeff / safety ** np.array([1, 3, 5])))
        low = bounds[0] @ coeff
        high = 2 - low


if __name__ == "__main__":
    for triple in schedule():
        print(f"    {triple},")
