"""Joint influence-function / delta-method inference for H-IME products."""
import numpy as np
from scipy.stats import norm


def infer_product(parts, *, alpha=.05):
    """Return coefficients, product, lower CI, upper CI, and SE.

    Each part is (slope, observation-wise IF) from the SAME intercept OLS.
    The product rule avoids division by estimates (valid also at zero).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    coefficients = np.array([b for b, _ in parts])
    product = float(np.prod(coefficients))
    influence = sum(np.prod(np.delete(coefficients, k))*z
                    for k, (_, z) in enumerate(parts))
    se = float(np.linalg.norm(influence)/len(influence))
    critical = 1.96 if alpha == .05 else float(norm.ppf(1-alpha/2))
    return (*coefficients, product), product-critical*se, product+critical*se, se
