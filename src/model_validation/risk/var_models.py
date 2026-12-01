
import numpy as np
from scipy.stats import norm


def _validate_returns(returns: np.ndarray) -> np.ndarray:
    """Validate and convert a one-dimensional return series."""

    values = np.asarray(returns, dtype=float)

    if values.ndim != 1:
        raise ValueError("Returns must be a one-dimensional array.")

    if len(values) < 2:
        raise ValueError("At least two return observations are required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Returns must contain only finite values.")

    return values


def _validate_confidence_level(confidence_level: float) -> None:
    """Validate the VaR confidence level."""

    if (
        isinstance(confidence_level, (bool, np.bool_))
        or not isinstance(
            confidence_level,
            (int, float, np.integer, np.floating),
        )
    ):
        raise ValueError(
            "Confidence level must be a numeric value strictly between "
            "0.5 and 1.0."
        )

    confidence_level = float(confidence_level)

    if (
        not np.isfinite(confidence_level)
        or not 0.5 < confidence_level < 1.0
    ):
        raise ValueError(
            "Confidence level must be strictly between 0.5 and 1.0."
        )


def historical_var(
    returns: np.ndarray,
    confidence_level: float = 0.99,
) -> float:
    """
    Calculate historical Value at Risk.

    VaR is expressed as a positive loss threshold where applicable.

    Parameters
    ----------
    returns:
        Historical portfolio returns as decimal values.
    confidence_level:
        VaR confidence level, for example 0.99.

    Returns
    -------
    float:
        Historical VaR as a decimal return loss threshold.
    """

    values = _validate_returns(returns)
    _validate_confidence_level(confidence_level)

    lower_quantile = 1.0 - confidence_level

    return float(-np.quantile(values, lower_quantile, method="linear"))


def gaussian_var(
    returns: np.ndarray,
    confidence_level: float = 0.99,
) -> float:
    """
    Calculate Gaussian parametric Value at Risk.

    Assumes portfolio returns follow a normal distribution.

    Parameters
    ----------
    returns:
        Historical portfolio returns as decimal values.
    confidence_level:
        VaR confidence level, for example 0.99.

    Returns
    -------
    float:
        Gaussian VaR as a decimal return loss threshold.
    """

    values = _validate_returns(returns)
    _validate_confidence_level(confidence_level)

    mean_return = float(np.mean(values))
    volatility = float(np.std(values, ddof=1))

    lower_quantile = 1.0 - confidence_level
    quantile = float(norm.ppf(lower_quantile))

    return -(mean_return + volatility * quantile)
