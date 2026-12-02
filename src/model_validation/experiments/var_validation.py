
import numpy as np
import pandas as pd

from scipy.stats import t


def generate_gaussian_returns(
    n_observations=5000,
    mean=0.0,
    volatility=0.01,
    seed=42,
):
    """Generate IID Gaussian returns."""
    rng = np.random.default_rng(seed)

    return rng.normal(
        loc=mean,
        scale=volatility,
        size=n_observations,
    )


def generate_student_t_returns(
    n_observations=5000,
    degrees_of_freedom=5,
    mean=0.0,
    volatility=0.01,
    seed=42,
):
    """Generate standardized Student-t returns with finite variance."""
    if degrees_of_freedom <= 2:
        raise ValueError("Degrees of freedom must exceed 2.")

    rng = np.random.default_rng(seed)

    innovations = rng.standard_t(
        df=degrees_of_freedom,
        size=n_observations,
    )

    # Standardize to unit variance before applying volatility.
    innovations *= np.sqrt(
        (degrees_of_freedom - 2) / degrees_of_freedom
    )

    return mean + volatility * innovations


def generate_garch_returns(
    n_observations=5000,
    mean=0.0,
    omega=0.000002,
    alpha=0.08,
    beta=0.90,
    seed=42,
):
    """Generate Gaussian GARCH(1,1) returns."""
    if omega <= 0:
        raise ValueError("omega must be positive.")

    if alpha < 0 or beta < 0 or alpha + beta >= 1:
        raise ValueError("Require alpha >= 0, beta >= 0 and alpha + beta < 1.")

    rng = np.random.default_rng(seed)

    innovations = rng.standard_normal(n_observations)
    conditional_variances = np.empty(n_observations)
    returns = np.empty(n_observations)

    unconditional_variance = omega / (1.0 - alpha - beta)
    conditional_variances[0] = unconditional_variance

    for index in range(n_observations):
        if index > 0:
            conditional_variances[index] = (
                omega
                + alpha * (returns[index - 1] - mean) ** 2
                + beta * conditional_variances[index - 1]
            )

        returns[index] = (
            mean
            + np.sqrt(conditional_variances[index]) * innovations[index]
        )

    return returns
