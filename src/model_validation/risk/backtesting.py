import numpy as np


def _validate_backtesting_inputs(
    realized_returns: np.ndarray,
    var_forecasts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    returns = np.asarray(realized_returns, dtype=float)
    forecasts = np.asarray(var_forecasts, dtype=float)

    if returns.ndim != 1 or forecasts.ndim != 1:
        raise ValueError("Returns and VaR forecasts must be one-dimensional.")

    if len(returns) == 0:
        raise ValueError("At least one observation is required.")

    if len(returns) != len(forecasts):
        raise ValueError("Returns and VaR forecasts must have equal lengths.")

    if not np.all(np.isfinite(returns)):
        raise ValueError("Returns must contain only finite values.")

    if not np.all(np.isfinite(forecasts)):
        raise ValueError("VaR forecasts must contain only finite values.")

    return returns, forecasts


def identify_var_exceptions(
    realized_returns: np.ndarray,
    var_forecasts: np.ndarray,
) -> np.ndarray:
    """
    Identify observations where realised losses exceed forecast VaR.

    Returns
    -------
    np.ndarray
        Boolean array. True indicates a VaR exception.
    """
    returns, forecasts = _validate_backtesting_inputs(
        realized_returns,
        var_forecasts,
    )

    return returns < -forecasts


def exception_rate(exceptions: np.ndarray) -> float:
    """
    Calculate the proportion of observations that are VaR exceptions.
    """
    values = np.asarray(exceptions)

    if values.ndim != 1:
        raise ValueError("Exceptions must be a one-dimensional array.")

    if len(values) == 0:
        raise ValueError("At least one observation is required.")

    if values.dtype != np.bool_:
        raise ValueError("Exceptions must be a boolean array.")

    return float(np.mean(values))